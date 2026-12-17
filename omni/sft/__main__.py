"""CLI for offline replay, importing existing clips, and bounded generation."""

import argparse
import configparser
import json
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from .gateway import MODES, STAGES, Gateway, load_config
from .language import check_candidate, check_result, english_demo
from .media import Media
from .preview import preview
from .schema import Candidate
from .workflow import Workflow, describe, encode, write_atomic


def from_demo(root, mode, language="en"):
    for path in sorted((root / "records").glob("S[1234].json")):
        record = json.loads(path.read_text("utf-8-sig"))
        if language == "en":
            english_demo(record)
        initial, second = record["teacher_1_input"], record["teacher_2_input"]
        case = Candidate(
            id=path.stem,
            scene=path.stem,
            dataset=record["dataset"],
            video_id=record["video_id"],
            focus=initial["focus"],
            events=initial["events"],
            task_constraint=second["task_constraint"],
            review=record["teacher_2_output"]["status"] == "review",
            **record["plan"],
        )
        supplied = {}
        if mode in ("replay", "with_evidence"):
            supplied["evidence"] = record["teacher_1_output"]
        if mode == "replay":
            action = record["teacher_2_output"]
            if action["status"] == "example":
                action["status"] = "ok"
            # Older manual cases contain no finer annotation of the synthetic request.
            action.setdefault("query_anchor_ids", action["visible_ids"])
            supplied["interaction"] = action
        yield case, supplied


def read_candidates(path, with_evidence):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            supplied = {"evidence": row.pop("evidence")} if with_evidence else {}
            yield Candidate.model_validate(row), supplied


def positive(s):
    value = int(s)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive number")
    return value


def default_demo():
    root = Path(__file__).resolve().parents[2]
    bundled = root / "examples" / "HoloAssist-SFT"
    return bundled if bundled.is_dir() else root.parent / "outputs" / "HoloAssist-SFT"


def parse(argv):
    cli = argparse.ArgumentParser(prog="python -m omni.sft")
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("prepare", "replay", "check", "collect", "run", "raw"):
        sub = commands.add_parser(name)
        sub.add_argument(
            "--out", type=Path, default=Path("runs/raw" if name == "raw" else "runs/sft")
        )
        sub.add_argument("--language", choices=("en", "zh"), default="en")
        sub.add_argument("--limit", type=positive)
        if name not in ("run", "raw"):
            sub.add_argument(
                "--source", type=Path, default=default_demo(), help="HoloAssist-SFT folder"
            )
        if name not in ("replay", "raw"):
            sub.add_argument("--with-evidence", action="store_true", help="reuse fact tables")
        if name != "prepare":
            sub.add_argument("--workers", type=positive, default=2)
            sub.add_argument("--seed", type=int, default=42)
            sub.add_argument(
                "--preview",
                type=positive,
                default=4 if name in ("collect", "replay", "raw") else None,
                help="render the first N dialogues as HTML",
            )
            sub.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
        if name == "run":
            sub.add_argument("--candidates", type=Path, required=True)
            sub.add_argument("--media-root", type=Path, required=True)
        if name == "raw":
            from .raw.pipeline import add_options

            add_options(sub, positive)
        if name in ("check", "collect", "run", "raw"):
            local = Path("sft.local.ini")
            sub.add_argument(
                "--config", type=Path, default=local if local.exists() else Path("sft.example.ini")
            )
            sub.add_argument("--prompts", type=Path)
            for stage in STAGES:
                sub.add_argument(f"--{stage}-model")
                sub.add_argument(f"--{stage}-base-url")
                sub.add_argument(f"--{stage}-api-key-env")
            sub.add_argument("--evidence-media-format", choices=("auto", *MODES))
            sub.add_argument(
                "--max-calls",
                type=positive,
                required=name == "run",
                default=None if name == "raw" else 8,
                help="total HTTP requests across both roles, including failures",
            )
    return cli.parse_args(argv)


def save_lines(path, rows):
    write_atomic(path, "".join(encode(x) + "\n" for x in rows))


def write_run_readme(target, summary):
    phase = (
        "Offline replay of manual annotations"
        if summary["mode"] == "replay"
        else "Model collection"
    )
    counts = summary["status"]
    lines = [
        "# Omni-Proactive SFT run",
        "",
        phase,
        "",
        f"Language code **{summary['language']}**. {summary['candidates']} candidate events.",
        "",
        "| Stage | Model or input | HTTP requests |",
        "|---|---|---:|",
    ]
    for role in summary["requests"]:
        model = summary["models"].get(role, "Supplied records")
        lines.append(f"| {role} | `{model}` | {summary['requests'][role]} |")
    lines += [
        "",
        f"Cache hits {summary['cache_hits']}. Sampling seed {summary['seed']}.",
        "",
        "| Disposition | Events |",
        "|---|---:|",
    ]
    for k in ("ok", "review", "insufficient", "error", "filtered", "language_filtered"):
        lines.append(f"| {k} | {counts.get(k, 0)} |")
    if summary["mode"] == "raw":
        lines.extend(
            [
                "",
                f"Not started under this budget: {summary['not_started']}.",
                "",
                "See [retrieval counts](index_summary.json), [proposals](index.jsonl) and [missing recordings](missing_media.jsonl).",
                "Reusable candidate records are in [candidates.jsonl](candidates.jsonl). Use this directory as the media root.",
                "",
                "| Scene | Accepted | Review | Insufficient | Filtered | Errors |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for key, s in sorted(summary["by_scene"].items()):
            lines.append(
                f"| {key} | {s.get('ok', 0)} | {s.get('review', 0)} | {s.get('insufficient', 0)} | {s.get('filtered', 0) + s.get('language_filtered', 0)} | {s.get('error', 0)} |"
            )
    lines += [
        "",
        f"- [scripts.jsonl](scripts.jsonl) contains {summary['scripts']} trajectories.",
        f"- [instances.jsonl](instances.jsonl) contains {summary['instances']} training windows.",
        f"- [review_instances.jsonl](review_instances.jsonl) keeps {summary['review_instances']} windows separate.",
        "- [audit.jsonl](audit.jsonl) records source facts and errors. Keep it out of model inputs.",
        "- [summary.json](summary.json) records request counts and model IDs.",
    ]
    if summary["preview"]:
        lines.append(
            "- [timeline.html](timeline.html) shows the initial question and the response to new evidence."
        )
    lines += [
        "",
        "Keep split_group together. Read clips by clip_interval, in step order. "
        "R marks a response decision and S marks silence. The files require a model-specific training adapter.",
    ]
    write_atomic(target / "README.md", "\n".join(lines) + "\n")


def main(argv=None):
    args = parse(argv)
    if args.language == "zh":
        args.out = args.out / "zh"
    if args.command == "raw":
        from .raw.pipeline import run_raw

        return run_raw(args, write_run_readme)
    live = args.command in ("run", "collect", "check")
    if args.command == "run":
        source = read_candidates(args.candidates, args.with_evidence)
    else:
        mode = "with_evidence" if getattr(args, "with_evidence", False) else args.command
        source = from_demo(args.source, mode, args.language)
    items = list(islice(source, args.limit))
    if not items or len({case.id for case, _ in items}) != len(items):
        raise ValueError(
            "no input or duplicate IDs. For the starter set, supply --source with records/ and media/"
        )
    if args.language == "en" and args.command in ("prepare", "check"):
        for case, supplied in items:
            check_candidate(case)
            if "evidence" in supplied:
                check_result("evidence", supplied["evidence"])
    if args.command == "prepare":
        target = args.out / ("with_evidence.jsonl" if args.with_evidence else "candidates.jsonl")
        save_lines(target, ({**case.model_dump(), **supplied} for case, supplied in items))
        print(encode({"prepared": len(items), "path": str(target), "requests": 0}))
        return 0

    gateway = None
    if live:
        stages = ("interaction",) if args.with_evidence else STAGES
        routes = load_config(args.config, stages, vars(args))
        if "evidence" in routes and not shutil.which(args.ffmpeg):
            raise ValueError("FFmpeg is required for the evidence node. Set --ffmpeg or FFMPEG.")
        gateway = Gateway(routes, args.max_calls, args.ffmpeg)
    media = Media(args.media_root if args.command == "run" else args.source, args.ffmpeg)
    graph = Workflow(
        media, args.out, gateway, getattr(args, "prompts", None), args.seed, args.language
    )
    if args.command == "check":
        for case, _ in items:
            media.verify(case)
        print(
            encode(
                {
                    "checked": len(items),
                    "language": args.language,
                    "requests": 0,
                    "routes": {
                        k: {"model": r.model, "media_format": r.media_format}
                        for k, r in routes.items()
                    },
                }
            )
        )
        return 0
    audit, scripts, review = [], [], []
    windows, review_windows = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for record, rows, samples in pool.map(graph.run, items):
            audit.append(record)
            if record["status"] == "ok":
                scripts.extend(rows)
                windows.extend(samples)
            elif record["status"] == "review":
                review.extend(rows)
                review_windows.extend(samples)
            elif record["status"] == "error":
                print(encode(record), file=sys.stderr)
    counts = Counter(r["status"] for r in audit)
    summary = {
        "mode": args.command,
        "language": args.language,
        "models": {k: route.model for k, route in routes.items()} if live else {},
        "preview": bool(args.preview),
        "candidates": len(audit),
        "status": dict(counts),
        "scripts": len(scripts),
        "review_scripts": len(review),
        "requests": gateway.calls if live else dict.fromkeys(STAGES, 0),
        "cache_hits": sum(
            t["origin"] == "cache" for r in audit for t in r.get("trace", {}).values()
        ),
        "timing": "alive_adapted_v1",
        "seed": args.seed,
        "instances": len(windows),
        "review_instances": len(review_windows),
    }
    # Replay never writes to the live output files or populates the model cache.
    target = args.out if live else args.out / "replay"
    save_lines(target / "audit.jsonl", audit)
    save_lines(target / "scripts.jsonl", scripts)
    save_lines(target / "instances.jsonl", windows)
    save_lines(target / "review_instances.jsonl", review_windows)
    save_lines(target / "review.jsonl", review)
    if args.preview:
        preview(
            target, media.root, audit, scripts + review, args.preview, args.command, args.language
        )
    write_atomic(target / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    write_run_readme(target, summary)
    print(encode(summary))
    return int(counts["error"] > 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, ValueError, configparser.Error, OSError) as err:
        sys.exit("omni.sft / " + describe(err))
