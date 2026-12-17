"""Small independent annotation pilot. Only --run performs external work."""
import argparse
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from . import pilot, settings
from .trial_config import CAP, parse
from .trial_api import Ledger, endpoints, invoke
from .trial_flow import pool_groups, run_scene
from .trial_report import render


def prior_attempts(root):
    folders = [root / "omni-1216b", root / "auto-1216c", *root.glob("trial-*")]
    return sum(sum(1 for _ in (d/"requests").glob("*-request.json")) for d in folders)


def launch(root, name, spec, cfg, ff, dest, groups, before):
    target = root / name
    target.mkdir()
    (target / "media").mkdir()
    (target / "models.ini").write_text(spec.serialize(), encoding="utf-8")
    ledger = Ledger(target, spec, CAP - before, partial(invoke, spec, cfg, dest, ff))
    with ThreadPoolExecutor(spec.workers) as ex:
        jobs = [ex.submit(run_scene, sc, groups[sc], target, ff, ledger) for sc in spec.scenes]
        rows = [job.result() for job in jobs]
    return finish(target, spec, rows, before, ledger)


def finish(target, spec, rows, before, ledger):
    summary = dict(language=spec.language, previous=before, attempts=ledger.used, limit=ledger.cap,
                   overall=before+ledger.used, passed=sum(r["status"]=="pending" for r in rows),
                   complete=sum(all(k in r for k in ("p","i","u")) for r in rows),
                   scene_calls={r["scene"]:r["scene_calls"] for r in rows},
                   attempted_candidates={r["scene"]:len(r["attempts"]) for r in rows},
                   screened_windows={r["scene"]:sum(b["windows"] for b in r["mining"]) for r in rows},
                   statuses={r["scene"]: r["status"] for r in rows})
    pilot.save(target / "summary.json", summary)
    pilot.save(target / "annotations.json", dict(run_id=target.name, models=spec.models, summary=summary,
               schema="isolated-trial-v3",
               items=rows, human_review=False, units="source seconds, observers relative to join"))
    render(target)
    print(pilot.dump(summary))
    return 0


def main():
    p = argparse.ArgumentParser(description="独立声画试标。默认只在服务器检查配置。")
    p.add_argument("--stdin", action="store_true")
    p.add_argument("--language", choices=("en", "zh"))
    p.add_argument("--run", metavar="TRIAL_NAME")
    args = p.parse_args()
    spec = parse(sys.stdin.buffer.read().decode("utf-8-sig") if args.stdin
                 else Path("models.ini").read_text(encoding="utf-8-sig"), default_language="en")
    if args.language:
        spec.language = args.language
    if sys.platform != "linux":
        raise ValueError("请使用 tools/try_models.py 连接 BJ2080。")
    import fcntl

    os.umask(0o077)
    cfg = settings.load_config(Path("config.local.json"))
    ff = settings.find_ffmpeg(cfg["paths"]["ffmpeg"])
    dest = endpoints(spec, cfg)
    groups = pool_groups(settings.read_pool(cfg["paths"]["pool"]), spec.scenes)
    root = Path("runs")
    if not args.run:
        before = prior_attempts(root)
        print("服务器配置检查通过，未测试网关是否提供这些模型。")
        print("候选数", {k: len(v) for k, v in groups.items()})
        print("此前已占用", before, "本次最多", max(0, min(spec.max_calls, CAP - before)))
        return 0
    if not re.fullmatch(r"trial-[a-zA-Z0-9_-]{1,60}", args.run):
        raise ValueError("运行名应以 trial- 开始。")
    root.mkdir(exist_ok=True)
    with (root / "trial.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("已有试标在运行，未另起批次。") from None
        before = prior_attempts(root)
        if before >= CAP or (root / args.run).exists():
            raise ValueError("累计预算耗尽或目录已存在，未发出请求。")
        return launch(root, args.run, spec, cfg, ff, dest, groups, before)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        print("试标无法继续。", exc, file=sys.stderr)
        sys.exit(2)
