"""Evaluate independent decisions at frozen cutoffs."""

import argparse
import configparser
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from .backends import prompt, service
from .data import fingerprint, load, write
from .metrics import compute
from .runner import Requests, evaluate, freeze, lines, predict

ROOT = Path(__file__).resolve().parents[2]


def positive(s):
    if int(s) < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(s)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    diagnostic = sub.add_parser(
        "audio-check", help="Send one real clip and its muted control. At most two requests."
    )
    diagnostic.add_argument("--model", required=True)
    diagnostic.add_argument("--out", type=Path, required=True)
    diagnostic.add_argument(
        "--config",
        type=Path,
        default=ROOT
        / ("eval.local.ini" if (ROOT / "eval.local.ini").is_file() else "eval.example.ini"),
    )
    diagnostic.add_argument("--ffmpeg", default=os.getenv("FFMPEG", "ffmpeg"))
    for command in ("render", "check", "run", "score"):
        ap = sub.add_parser(command)
        ap.add_argument(
            "--data", type=Path, required=True, help="v2 directory with inputs and private keys"
        )
        ap.add_argument("--media-root", type=Path, help="default <data>/media")
        ap.add_argument("--ffmpeg", default=os.getenv("FFMPEG", "ffmpeg"))
        if command == "render":
            ap.add_argument("--sources", type=Path, required=True)
            continue
        ap.add_argument("--split", choices=["test", "dev", "pilot"], default="test")
        if command == "check":
            continue
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument(
            "--config",
            type=Path,
            default=ROOT
            / ("eval.local.ini" if (ROOT / "eval.local.ini").is_file() else "eval.example.ini"),
        )
        ap.add_argument("--judge", help="opt in to a separate text judge section")
        ap.add_argument(
            "--max-calls", type=positive, help="hard total across all routes in this process"
        )
        ap.add_argument("--workers", type=positive, default=2)
        if command == "run":
            ap.add_argument("--models", nargs="+", required=True, help="sections of eval.local.ini")
        else:
            ap.add_argument("--predictions", type=Path, required=True)
            ap.add_argument("--reviews", type=Path, help="scored subset of pending-review.jsonl")
    return p


def execute(a):
    if a.command == "audio-check":
        from .audio_check import check

        report = check(ROOT, a.out, a.model, service(a.config, a.model), a.ffmpeg)
        print(json.dumps(report, ensure_ascii=False))
        return int(not report["passed"])
    media = a.media_root or a.data / "media"
    if a.command == "render":
        from .render import render

        print(json.dumps(render(a.data, a.sources, media, a.ffmpeg)))
        return 0
    rows, keys, hashes = load(a.data, media, a.split, a.ffmpeg)
    scope = {
        "split": a.split,
        "questions": len(keys),
        "unique_clips": len(set(hashes.values())),
        "fingerprint": fingerprint([rows, keys, hashes]),
        "status": "demo" if a.split == "pilot" else "approved",
    }
    if a.command == "check":
        counts = compute(keys, {})["overall"]
        print(
            json.dumps(
                {
                    **scope,
                    "episodes": counts["episodes"],
                    "P_labels": counts["P"]["support"],
                    "tasks": dict(Counter(k["task"] for k in keys)),
                    "pairs": counts["pairs"]["count"],
                    "requests": 0,
                },
                ensure_ascii=False,
            )
        )
        return 0
    budget = Requests(a.workers, a.max_calls, a.ffmpeg)
    judge = service(a.config, a.judge) if a.judge else None
    if judge and judge.protocol != "judge":
        raise ValueError("judge must use a text-only judge profile")
    services = {}
    if a.command == "run":
        for name in a.models:
            svc = service(a.config, name)
            if name in services or svc.protocol == "judge":
                raise ValueError("choose distinct audiovisual model sections")
            if judge and judge.route.model == svc.route.model:
                raise ValueError("choose a separate judge")
            services[name] = svc
    else:
        services["imported"] = None
    result = {}
    incomplete = False
    for name, svc in services.items():
        out = a.out / name if svc else a.out
        spec = {
            **scope,
            "name": name,
            "model": svc.identity() if svc else None,
            "prompt_hash": fingerprint([prompt(r) for r in rows.values()]),
        }
        if svc:
            freeze(out, spec)
            preds, requests = predict(rows, media, hashes, svc, out, budget)
        else:
            preds = lines(a.predictions)
            spec["prediction_file_hash"] = fingerprint(preds)
            freeze(out, spec)
            requests = {}
        report = evaluate(rows, keys, preds, out, budget, judge, getattr(a, "reviews", None))
        report.update(spec)
        report["model_requests"] = requests
        report["provisional"] = bool(report["overall"]["pending"] or a.split != "test")
        write(out / "scores.json", report)
        summary = report["overall"]
        result[name] = {
            "P_macro_f1": summary["P"]["macro_f1"],
            "I_accuracy": summary["I"]["accuracy"],
            "U_accuracy": summary["U"]["accuracy"],
            "U_counterfactual": summary["U_counterfactual"]["accuracy"],
            "pair_acc": summary["pairs"]["pair_acc"],
            "pair_coverage": summary["pairs"]["coverage"],
            "pending": summary["pending"],
            "missing_predictions": report["missing_predictions"],
            "provisional": report["provisional"],
            "model_requests": requests,
            "judge_requests": report["judge_requests"],
        }
        incomplete |= bool(report["missing_predictions"] or report["judge_requests"].get("errors"))
    doc = {**scope, "attempts": budget.attempts, "results": result}
    write(a.out / "comparison.json", doc)
    print(json.dumps(doc, ensure_ascii=False))
    return int(incomplete)


def main(argv=None):
    try:
        return execute(parser().parse_args(argv))
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        configparser.Error,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Evaluation stopped. {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
