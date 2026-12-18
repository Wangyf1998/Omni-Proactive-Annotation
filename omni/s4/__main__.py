"""Retrieve S4 verification windows, then construct and blind-check Benchmark pilots."""

import argparse
import json
import os
from pathlib import Path

from ..sft.raw.sources import DATASETS
from .pipeline import run


def positive(x):
    n = int(x)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-root", type=Path, nargs="+")
    source.add_argument(
        "--candidates", type=Path, help="local candidates.jsonl from an earlier index"
    )
    p.add_argument("--dataset", choices=["auto", *DATASETS], default="auto")
    p.add_argument("--per-video", type=positive, default=3)
    p.add_argument("--limit", type=positive)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ffmpeg", default=os.getenv("FFMPEG", "ffmpeg"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="cut original media offline")
    mode.add_argument("--index-only", action="store_true", help="no FFmpeg or HTTP")
    p.add_argument("--language", choices=["en", "zh"], default="en")
    p.add_argument("--channel", choices=["speech", "query", "both"], default="speech")
    p.add_argument("--config", type=Path)
    p.add_argument(
        "--max-calls", type=positive, help="total across models, ASR and TTS for this run"
    )
    return p


def main():
    cli = parser()
    try:
        report = run(cli.parse_args())
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        cli.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(report["status"].get("error")))


if __name__ == "__main__":
    raise SystemExit(main())
