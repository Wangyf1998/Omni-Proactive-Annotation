"""Build reviewable Benchmark items. No network use outside explicit live collection."""

import json
import math
import re
import shutil
from collections import Counter
from itertools import islice
from pathlib import Path

from ..eval.data import encoded, write
from ..sft.gateway import Gateway, load_config
from ..sft.language import english
from ..sft.media import digest
from ..sft.raw.cuts import transcode
from ..sft.raw.sources import Source
from .contracts import (
    Review,
    check_locations,
    job,
    validate_blind,
    validate_claim,
    validate_result,
    validate_source,
)
from .export import episode, publish, request_for
from .media import VOICE_LEAD_S, compose, prefix_duration, prepare, wav_for
from .mining import discover
from .speech import Speech, verify_readback


class Budget:
    def __init__(self, limit):
        self.limit = limit
        self.used = Counter()

    @property
    def left(self):
        return self.limit - sum(self.used.values())

    def __call__(self, stage):
        if self.left <= 0:
            raise RuntimeError("total call cap reached")
        self.used[stage] += 1


def candidates(path):
    """Only an operator-supplied local index may select files or timestamps."""
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            src = Path(row["file"])
            row["file"] = str((path.parent / src).resolve())
            yield row


def services(args, budget):
    routes = load_config(args.config)
    gateway = Gateway(routes, args.max_calls, args.ffmpeg)
    speech = None
    if args.channel != "query":
        speech = Speech(args.config, budget)
        speech.validate()

    def generate(stage, prompt, payload, clips):
        route = "evidence" if clips else "interaction"
        budget(stage)
        return gateway.generate(route, prompt, encoded(payload), clips)

    return generate, speech


def shared(row, base, args, generate, speech, log):
    prefix, check = base / "prefix.mp4", base / "check.mp4"
    source = {k: row[k] for k in ("start_s", "cut_s", "end_s", "events")}
    log["source_hashes"] = {p.name: digest(p) for p in (prefix, check)}
    if speech:
        # Keep ASR results separate. No transcript is sent to the blind observer.
        transcripts = {}
        log["stage"] = "source_asr"
        for path in (prefix, check):
            wav = path.with_suffix(".wav")
            wav_for(path, wav, args.ffmpeg)
            transcripts[path.stem] = speech.transcribe(wav)
        log["transcripts"] = source["asr_hints"] = transcripts
    log["stage"] = "ground"
    g = job(args.language, "ground", source, [prefix, check], generate)
    log["ground"] = g.model_dump()
    validate_source(
        g, round(row["cut_s"] - row["start_s"], 6), round(row["end_s"] - row["cut_s"], 6)
    )
    if g.verification.start_s < 1:
        raise Review("insufficient source interval before independent verification")
    log["stage"] = "construct"
    # No verification object, source events, complete video, hidden value or ASR transcript.
    payload = g.model_dump(
        include={"target", "unit", "reference_state", "context", "clue", "fallibility"}
    )
    c = job(args.language, "construct", payload, [], generate)
    log["construct"] = c.model_dump()
    validate_claim(g, c)
    if args.language == "en":
        english([c.claim, c.request], "constructed English report and request")
    # The check's first usable result bounds the material released to U.
    log["stage"] = "trim"
    duration = min(
        round(row["end_s"] - row["cut_s"], 6), math.ceil(g.verification.ready_s * 25) / 25
    )
    transcode(
        args.ffmpeg,
        Source(Path(row["file"]), row["offset_s"]),
        (row["cut_s"], round(row["cut_s"] + duration, 6)),
        base / "result.mp4",
    )
    return g, c


def variant(row, base, channel, args, generate, speech, common, log):
    g, c = common
    folder = base / channel
    folder.mkdir()
    shutil.copyfile(base / "prefix.mp4", folder / "prefix.mp4")
    shutil.copyfile(base / "result.mp4", folder / "check.mp4")
    voice = None
    if channel == "speech":
        log["stage"] = "tts"
        voice = folder / "voice.wav"
        speech.synthesize(c.claim, voice)
    log["stage"] = "compose"
    timing = compose(folder, voice, args.ffmpeg)
    visible = folder / "visible.mp4"
    log.update(
        cut_s=timing[0],
        end_s=timing[1],
        visible_sha256=digest(visible),
        session_sha256=digest(folder / "session.mp4"),
    )
    if voice:
        log["stage"] = "readback"
        wav = folder / "rendered_voice.wav"
        wav_for(visible, wav, args.ffmpeg, start=prefix_duration(row), end=timing[0])
        log["readback"] = speech.transcribe(wav)
        try:
            verify_readback(c.claim, log["readback"])
        except ValueError as exc:
            raise Review(str(exc)) from exc
    log["stage"] = "observe"
    public = {"request": request_for(c, channel)}
    observer = job(args.language, "observe", public, [visible], generate)
    log["observer"] = observer.model_dump()
    validate_blind(g, c, observer)
    check_locations(g, c, observer, channel, prefix_duration(row) + VOICE_LEAD_S, timing[0])
    log["stage"] = "resolve"
    result = job(
        args.language,
        "resolve",
        dict(public, inquiry=observer.question),
        [visible, folder / "check.mp4"],
        generate,
    )
    log["resolution"] = result.model_dump()
    validate_result(g, result)
    if args.language == "en":
        english(
            [
                observer.question,
                observer.equivalent,
                *(x.text for x in observer.distractors),
                result.reference,
                *result.require,
                *result.reject,
            ],
            "English P/I/U",
        )
    log["stage"] = "derive"
    item, av = episode(row, channel, args.language, timing, g, c, observer, result)
    log.update(
        status="pending_review",
        episode_id=item["episode_id"],
        corroborated=av["construction"]["corroborated"],
    )
    return item, av, folder


def failed(log, exc):
    log["status"] = "review" if isinstance(exc, Review) else "error"
    log["reason"] = str(exc)[:400]


FAILURES = (ValueError, RuntimeError, OSError, KeyError, TypeError)


def run(args):
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("choose a new or empty run directory")
    out.mkdir(parents=True, exist_ok=True)
    live = not (args.index_only or args.prepare_only)
    if not args.index_only and not shutil.which(args.ffmpeg):
        raise ValueError("supply FFmpeg using --ffmpeg or FFMPEG")
    budget = Budget(args.max_calls or 0)
    modes = ("query", "speech") if args.channel == "both" else (args.channel,)
    cost = {"query": 4, "speech": 8, "both": 10}[args.channel]
    if live:
        if not args.config or budget.left < cost:
            raise ValueError(f"live collection needs --config and --max-calls of at least {cost}")
        generate, speech = services(args, budget)
    rows = (
        candidates(args.candidates)
        if args.candidates
        else discover(args.dataset_root, out, args.dataset, args.per_video)
    )
    seen = set()
    with (out / "candidates.jsonl").open("w", encoding="utf8") as f:
        for row in islice(rows, args.limit):
            uid = row["id"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", uid) or uid.casefold() in seen:
                raise ValueError("unsafe or duplicate candidate ID")
            seen.add(uid.casefold())
            f.write(encoded(row) + "\n")
    counts = Counter()
    drafts = []
    started = 0
    with (out / "audit.jsonl").open("w", encoding="utf8") as log:

        def emit(value):
            counts[value["status"]] += 1
            log.write(encoded(value) + "\n")
            log.flush()

        for row in candidates(out / "candidates.jsonl"):
            if args.index_only or (live and budget.left < cost):
                break
            started += 1
            base = out / "jobs" / ("event-" + row["id"])
            parent = {"id": row["id"], "stage": "prepare"}
            try:
                prepare(row, base, args.ffmpeg)
                if not live:
                    emit(dict(parent, status="prepared"))
                    continue
                common = shared(row, base, args, generate, speech, parent)
            except FAILURES as exc:
                failed(parent, exc)
                emit(parent)
                continue
            emit(dict(parent, status="constructed"))
            for channel in modes:
                entry = {"id": row["id"], "channel": channel, "stage": "materialize"}
                try:
                    drafts.append(
                        variant(row, base, channel, args, generate, speech, common, entry)
                    )
                except FAILURES as exc:
                    failed(entry, exc)
                emit(entry)
    with (out / "recordings.jsonl").open("w", encoding="utf8") as stream:
        for _, av, _ in drafts:
            stream.write(encoded(av) + "\n")
    plans = publish(out, drafts, args.language)
    truth_sources = Counter(av["construction"]["corroborated"] for _, av, _ in drafts)
    unique = {folder.parent: av["construction"]["corroborated"] for _, av, folder in drafts}
    by_channel = {
        mode: Counter(
            av["construction"]["corroborated"] for _, av, folder in drafts if folder.name == mode
        )
        for mode in modes
    }
    report = {
        "mode": "collect" if live else "index" if args.index_only else "prepare",
        "channel": args.channel,
        "language": args.language,
        "candidates": len(seen),
        "started": started,
        "not_started": len(seen) - started,
        "status": dict(counts),
        "plans": plans,
        "pending_variants": len(drafts),
        "corroborated_by_variant": dict(truth_sources),
        "corroborated_by_event": dict(Counter(unique.values())),
        "corroborated_by_channel": by_channel,
        "one_sided_channels": [k for k, v in by_channel.items() if len(v) == 1],
        "pending_events": len(unique),
        "requests": dict(budget.used),
        "total_calls": sum(budget.used.values()),
        "call_cap": budget.limit,
        "max_calls_per_candidate": cost if live else 0,
        "automatic_approvals": 0,
    }
    write(out / "summary.json", report)
    return report
