"""Command line for preparing, running and auditing an annotation job."""

import argparse
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path

from . import check, render
from .client import Client
from .pilot import Pilot, sample
from .settings import (
    ID,
    MEDIA,
    SCENES,
    STAGES,
    api_credentials,
    find_ffmpeg,
    load_config,
    missing_models,
    provider_options,
    read_pool,
    validate_models,
)

DEFAULT = Path(__file__).resolve().parents[1] / "config.json"


def arguments(argv):
    parser = argparse.ArgumentParser(
        prog="python3 -m omni", description="Omni-Proactive 音视频标注"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, help_text in [
        ("plan", "不联网，核对候选池和抽样计划"),
        ("doctor", "只读检查模型配置、路径与工具"),
        ("run", "实际发起 API 请求并生成复核页面"),
    ]:
        s = sub.add_parser(name, help=help_text)
        s.add_argument("--config", type=Path, default=DEFAULT)
        s.add_argument("--pool", type=Path, help="临时覆盖候选 JSON 文件路径")
        if name == "run":
            s.add_argument("--name", help="本次输出子目录，默认使用 UTC 时间")
            s.add_argument("--max-calls", type=int, help="只允许调低配置中的请求上限")
            s.add_argument(
                "--workers",
                type=int,
                choices=range(1, len(SCENES) + 1),
                default=1,
                help="最多并行处理几个不同场景的候选，默认 1",
            )
    for name, help_text in [
        ("check", "检查运行记录、证据与四类覆盖"),
        ("render", "从已有运行目录重新生成 HTML"),
    ]:
        s = sub.add_parser(name, help=help_text)
        s.add_argument("directory", type=Path)
    return parser.parse_args(argv)


def pool_summary(records, cfg):
    s = cfg["sampling"]
    by_scene = Counter(x["stratum"] for x in records)
    dropped = sum(len(x.get("excluded_intervals", [])) for x in records)
    sources = {(x["source"]["dataset"], x["source"]["video"]) for x in records}
    print(f"{len(records)} 个候选窗，{len(sources)} 条母片，略过 {dropped} 个起止倒置的原始事件。")
    for sc in SCENES:
        part = [x for x in records if x["stratum"] == sc]
        chosen = sample(part, s["batch_per_scene"], s["seed"] + sc + "0")
        print(f"{sc} 候选 {by_scene[sc]}，首轮抽取 {len(chosen)}")
    print(f"最多 {s['rounds']} 轮，请求上限 {s['max_calls']} 次。预览不调用推理服务。")
    print("四类各一次入选需 19 次请求（3 次文本批处理，16 次独立音视频）。")
    if s["max_calls"] < 19:
        print("当前上限只够部分场景。")


def doctor(cfg):
    missing = missing_models(cfg["models"])
    errors = []
    for k in STAGES:
        print(
            f"{k:<8} {'原声视频' if k in MEDIA else '文本'}   {'未填写' if k in missing else '已配置'}"
        )
    if missing:
        errors.append("请填写 " + ", ".join(missing))
    paths = cfg["paths"]
    checks = [
        ("requests", find_spec("requests") is not None),
        ("临时目录", Path(paths["work"]).is_dir() and os.access(paths["work"], os.W_OK)),
        (
            "认证文件或进程变量",
            Path(cfg["api"]["env_file"]).is_file()
            or all(
                os.environ.get(p[e])
                for p in provider_options(cfg["api"])
                for e in ("base_url_env", "api_key_env")
            ),
        ),
    ]
    for label, ok in checks:
        print(label, "可用" if ok else "缺失")
        if not ok:
            errors.append(label)
    try:
        print("FFmpeg", find_ffmpeg(paths["ffmpeg"]))
    except ValueError as e:
        errors.append(str(e))
    try:
        pool_summary(read_pool(paths["pool"]), cfg)
    except (OSError, ValueError) as e:
        errors.append(str(e))
    if errors:
        print("未就绪，" + "，".join(errors), file=sys.stderr)
        return 2
    print("静态检查通过。未读取密钥内容，未测试服务可用性。")
    return 0


def verify(directory):
    errors = check.validate(directory)
    for msg in errors[:24]:
        print("·", msg, file=sys.stderr)
    if errors:
        print(f"审核未通过，共 {len(errors)} 项。", file=sys.stderr)
        return 3
    print("四类 × 三能力的题目、声画文件与请求记录一致。仍需人工核实内容。")
    return 0


def routing_client(api, ff):
    clients = []
    for option in provider_options(api):
        base, key = api_credentials(option)
        clients.append(
            Client(
                base,
                key,
                ffmpeg=ff,
                **{k: option[k] for k in ("media_format", "timeout_s", "max_media_mb")},
            )
        )

    def invoke(model, text, media=None):
        return clients[0 if media is None else -1](model, text, media)

    return invoke


def launch(args, cfg):
    validate_models(cfg["models"])
    s = cfg["sampling"]
    limit = s["max_calls"] if args.max_calls is None else args.max_calls
    if not 1 <= limit <= s["max_calls"]:
        raise ValueError("--max-calls 必须在 1 和配置上限之间")
    name = args.name or datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
    if not ID.fullmatch(name):
        raise ValueError("运行名称应以字母或数字开头且不得包含路径")
    d = Path(cfg["paths"]["runs"]) / name
    if d.exists():
        raise ValueError("输出目录已存在，请使用新的 --name 以保留已有记录")
    if find_spec("requests") is None:
        raise ValueError("请在服务器环境安装 requirements.txt")
    paths = cfg["paths"]
    ff = find_ffmpeg(paths["ffmpeg"])
    work = Path(paths["work"])
    if not work.is_dir() or not os.access(work, os.W_OK):
        raise ValueError("临时目录不可写")
    records = read_pool(paths["pool"])
    client = routing_client(cfg["api"], ff)
    print(f"本次运行目录 {d}，最多 {limit} 次调用，候选并发数 {args.workers}。", flush=True)
    pilot = Pilot(d, cfg["models"], client, ff, limit)
    missing = pilot.run(
        records,
        rounds=s["rounds"],
        batch=s["batch_per_scene"],
        seed=s["seed"],
        work=work,
        workers=args.workers,
    )
    print(f"调用记录 {pilot.used} 条，试标入选 {len(pilot.items)} 类。复核页 {d / 'index.html'}")
    if missing:
        print("缺少通过审核的场景 " + ", ".join(missing), file=sys.stderr)
        return 3
    return verify(d)


def main(argv=None):
    args = arguments(argv)
    try:
        if args.cmd == "check":
            return verify(args.directory)
        if args.cmd == "render":
            print(render.render(args.directory))
            return 0
        cfg = load_config(args.config)
        if args.pool:
            cfg["paths"]["pool"] = str(args.pool.expanduser().resolve())
        if args.cmd == "doctor":
            return doctor(cfg)
        if args.cmd == "plan":
            pool_summary(read_pool(cfg["paths"]["pool"]), cfg)
            return 0
        return launch(args, cfg)
    except (ValueError, OSError, RuntimeError) as exc:
        print("无法执行，" + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
