"""Stream local datasets through retrieval, batched selection, rendering and the SFT graph."""

import json
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from ..gateway import Gateway, load_config
from ..language import check_candidate, english
from ..preview import preview
from ..workflow import Workflow, describe, encode, fingerprint, write_atomic
from .cuts import Cutter
from .mining import balanced, proposals
from .sources import DATASETS, Corpus


def add_options(parser, positive):
    parser.add_argument(
        "--dataset-root",
        "--data-root",
        type=Path,
        nargs="+",
        action="extend",
        required=True,
        help="One or more local dataset directories. Annotation and MP4 roots may be separate.",
    )
    parser.add_argument("--dataset", choices=("auto", *DATASETS), default="auto")
    parser.add_argument(
        "--per-video",
        type=positive,
        default=2,
        help="maximum non-neighboring proposals per scene and recording",
    )
    parser.add_argument(
        "--scenes", nargs="+", choices=("S1", "S2", "S3", "S4"), default=["S1", "S2", "S3", "S4"]
    )
    parser.add_argument("--selection", choices=("semantic", "rules"), default="semantic")
    parser.add_argument("--miner-batch", type=positive, default=8)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--index-only",
        "--dry-run",
        action="store_true",
        help="enumerate annotation proposals, including missing media, without HTTP or FFmpeg",
    )
    group.add_argument(
        "--prepare-only",
        action="store_true",
        help="cut rule proposals into reusable media and candidates.jsonl without HTTP",
    )


def discover(args):
    corpus = Corpus(args.dataset_root, args.out, args.dataset)
    stats = defaultdict(Counter)
    found = {}
    missing = []
    for rec in corpus.recordings():
        count = stats[rec.dataset]
        count["recordings"] += 1
        count["events"] += len(rec.events)
        sources = corpus.sources(rec.video)
        if not sources:
            count["missing_media"] += 1
            missing.append({"dataset": rec.dataset, "video_id": rec.video})
            if not args.index_only:
                continue
        else:
            count["located_recordings"] += 1
        for src in sources or [None]:
            for proposal in proposals(rec, src, args.per_video):
                case = proposal.case
                if case.scene not in args.scenes or case.id in found:
                    continue
                found[case.id] = proposal
                count[case.scene] += 1
    items = list(balanced(found.values()))
    summary = {
        "datasets": dict(stats),
        "rule_proposals": len(items),
        "by_scene": dict(Counter(p.case.scene for p in items)),
        "by_rule": dict(Counter(p.rule for p in items)),
        "with_media": sum(p.source is not None for p in items),
    }
    write_atomic(args.out / "missing_media.jsonl", "".join(encode(m) + "\n" for m in missing))
    write_atomic(args.out / "index.jsonl", "".join(encode(p.info()) + "\n" for p in items))
    write_atomic(args.out / "index_summary.json", json.dumps(summary, indent=2) + "\n")
    return items[: args.limit], summary


def select(batch, gateway, prompt, out, language):
    """A semantic batch may only retain IDs, never supply filenames or timestamps."""
    payload = encode({"candidates": [p.brief() for p in batch]})
    key = fingerprint(
        ["raw-miner-v1", language, gateway.routes["miner"].identity(), prompt, payload]
    )
    path = out / "cache" / "miner" / (key + ".json")
    cached = path.is_file()
    raw = (
        json.loads(path.read_text("utf-8"))
        if cached
        else gateway.generate("miner", prompt, payload, [])
    )
    ids = raw.get("selected")
    if (
        set(raw) != {"selected"}
        or not isinstance(ids, list)
        or not all(isinstance(x, str) for x in ids)
        or len(set(ids)) != len(ids)
        or not set(ids) <= {p.case.id for p in batch}
    ):
        raise ValueError("miner returned an invalid list or an unknown candidate ID")
    if not cached:
        write_atomic(path, encode(raw))
    return set(ids), {"key": key, "origin": "cache" if cached else "generated"}


def make_batch(cutter, proposal):
    c = proposal.case
    try:
        hashes = cutter.make(c, c.files)
        return (
            {"id": c.id, "candidate": c.model_dump(), "hashes": hashes, "status": "prepared"},
            [],
            [],
        )
    except Exception as exc:
        return {"id": c.id, "status": "error", "reason": describe(exc)}, [], []


def run_raw(args, readme):
    out = args.out
    live = not (args.index_only or args.prepare_only)
    if not args.index_only and not shutil.which(args.ffmpeg):
        raise ValueError("FFmpeg not found. Supply --ffmpeg or set FFMPEG.")
    items, index = discover(args)
    if args.index_only:
        print(encode({**index, "mode": "index", "requests": 0}))
        return int(not items)
    if not items:
        raise ValueError(
            "No candidates with local media. Inspect index_summary.json and missing_media.jsonl. Use --index-only for annotation-only retrieval."
        )
    cutter = Cutter(out, args.ffmpeg, {p.case.id: p.source for p in items})
    semantic = live and args.selection == "semantic"
    batch_size = args.miner_batch
    maximum = 2 * len(items) + ((len(items) + batch_size - 1) // batch_size if semantic else 0)
    cap = args.max_calls if args.max_calls is not None else maximum
    routes = {}
    if live:
        routes = load_config(args.config, overrides=vars(args))
        if semantic:
            routes["miner"] = routes["interaction"]
            directory = (
                args.prompts or Path(__file__).resolve().parents[1] / "prompts" / args.language
            )
            miner_prompt = (directory / "miner.txt").read_text("utf-8-sig")
            if args.language == "en":
                english([miner_prompt], "miner prompt")
        gateway = Gateway(routes, cap, args.ffmpeg)
        graph = Workflow(cutter, out, gateway, args.prompts, args.seed, args.language)
        print(
            encode(
                {
                    "jobs": len(items),
                    "upper_bound_requests": min(maximum, cap),
                    "selection": args.selection,
                    "language": args.language,
                }
            ),
            file=sys.stderr,
        )
    # Keep large candidate pools streaming. Each completed record and its clips are resumable.
    status = Counter()
    per_scene = defaultdict(Counter)
    per_dataset = defaultdict(Counter)
    counts = Counter()
    preview_audit, preview_rows = [], []
    paths = ["candidates", "audit"] if live else ["candidates", "prepare_audit"]
    if live:
        paths += ["scripts", "instances", "review", "review_instances"]
    with ExitStack() as stack:
        streams = {
            k: stack.enter_context((out / (k + ".jsonl.tmp")).open("w", encoding="utf-8"))
            for k in paths
        }
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=args.workers))

        def emit(file, obj):
            streams[file].write(encode(obj) + "\n")

        def record(p, r, rows=(), windows=()):
            c = p.case
            state = r["status"]
            status[state] += 1
            per_scene[c.scene][state] += 1
            per_dataset[c.dataset][state] += 1
            r["proposal"] = p.info()
            r["language"] = args.language
            emit("audit" if live else "prepare_audit", r)
            if state == "error":
                print(encode({"id": c.id, "reason": r["reason"]}), file=sys.stderr)
            if state in ("prepared", "ok", "review"):
                candidate = dict(r["candidate"])
                if state == "review":
                    candidate["review"] = True
                emit("candidates", candidate)
            if state in ("ok", "review"):
                main = state == "ok"
                for name, bundle in (
                    ("scripts" if main else "review", rows),
                    ("instances" if main else "review_instances", windows),
                ):
                    counts[name] += len(bundle)
                    for entry in bundle:
                        emit(name, entry)
                if len(preview_audit) < args.preview:
                    preview_audit.append(r)
                    preview_rows.extend(rows)
            counts["cache_hits"] += sum(t["origin"] == "cache" for t in r.get("trace", {}).values())

        for pos in range(0, len(items), batch_size):
            # Check budgets between batches. The gateway enforces the exact total across threads.
            if live and sum(gateway.calls.values()) >= cap:
                break
            batch = []
            for p in items[pos : pos + batch_size]:
                try:
                    if args.language == "en":
                        check_candidate(p.case)
                    batch.append(p)
                except ValueError as exc:
                    record(
                        p, {"id": p.case.id, "status": "language_filtered", "reason": describe(exc)}
                    )
            if not batch:
                continue
            miner_trace = {}
            if semantic:
                try:
                    keep, miner_trace = select(batch, gateway, miner_prompt, out, args.language)
                except (ValueError, RuntimeError, OSError) as exc:
                    for p in batch:
                        record(
                            p,
                            {
                                "id": p.case.id,
                                "status": "error",
                                "reason": "miner / " + describe(exc),
                            },
                        )
                    continue
                counts["cache_hits"] += int(miner_trace["origin"] == "cache")
                for p in batch:
                    if p.case.id not in keep:
                        record(p, {"id": p.case.id, "status": "filtered", "miner": miner_trace})
                batch = [p for p in batch if p.case.id in keep]
            if live:
                jobs = pool.map(graph.run, ((p.case, {}) for p in batch))
            else:
                jobs = pool.map(lambda p: make_batch(cutter, p), batch)
            for p, (r, rows, windows) in zip(batch, jobs):
                if miner_trace:
                    r["miner"] = miner_trace
                record(p, r, rows, windows)
            for stream in streams.values():
                stream.flush()
    for name in paths:
        (out / (name + ".jsonl.tmp")).replace(out / (name + ".jsonl"))
    summary = {
        "mode": "raw" if live else "prepare-only",
        "language": args.language,
        "models": {k: v.model for k, v in routes.items()},
        "preview": live,
        "timing": "alive_adapted_v1" if live else None,
        "selection": args.selection if live else "rules",
        "seed": args.seed,
        "candidates": len(items),
        "status": dict(status),
        "by_scene": dict(per_scene),
        "by_dataset": dict(per_dataset),
        "not_started": len(items) - sum(status.values()),
        "index": index,
        "requests": gateway.calls if live else {},
        "request_cap": cap if live else 0,
        "cache_hits": counts["cache_hits"],
        "scripts": counts["scripts"],
        "instances": counts["instances"],
        "review_scripts": counts["review"],
        "review_instances": counts["review_instances"],
    }
    if live:
        preview(out, cutter.root, preview_audit, preview_rows, args.preview, "raw", args.language)
        readme(out, summary)
    write_atomic(
        out / ("summary.json" if live else "prepare_summary.json"),
        json.dumps(summary, indent=2) + "\n",
    )
    print(encode(summary))
    return int(bool(status["error"] or summary["not_started"]))
