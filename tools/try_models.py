"""Check the editable model file, or forward it to the BJ2080-only trial runner."""
import argparse
import secrets
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omni.trial_config import parse


def main():
    p = argparse.ArgumentParser(description="默认仅检查本地 models.ini，不联网。")
    p.add_argument("--config",type=Path,default=ROOT/"models.ini",help="另选模型表，不覆盖 models.ini")
    p.add_argument("--language", choices=("en", "zh"), help="覆盖试标语言，未配置时默认英文")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="在 BJ2080 做离线预检，不调用模型")
    group.add_argument("--run", action="store_true", help="在 BJ2080 启动一次真实试标，取回预览与标注")
    args = p.parse_args()
    spec = parse(args.config.read_text(encoding="utf-8-sig"), default_language="en")
    if args.language:
        spec.language = args.language
    print("模型名已填齐。场景", ", ".join(spec.scenes), "语言", spec.language,
          "本次请求上限", spec.max_calls, flush=True)
    if not args.check and not args.run:
        return
    name = "trial-" + datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
    repo = "works/omni-proactive-annotation"
    cmd = f"cd ~/{repo} && python3 -u -B -m omni.trial --stdin"
    if args.run:
        cmd += " --run " + name
        print("BJ2080 运行目录", "~/" + repo + "/runs/" + name, flush=True)
    options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30"]
    subprocess.run(["ssh", *options, "BJ2080", cmd], input=spec.serialize().encode(), check=True)
    if args.run:
        dest = ROOT.parent / "outputs" / name
        dest.mkdir(parents=True)
        files = ("summary.json", "annotations.json", "preview.html")
        subprocess.run(["scp", *options, *[f"BJ2080:{repo}/runs/{name}/{f}" for f in files],
                        str(dest)], check=True)
        print("离线预览", dest / "preview.html")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print("未能完成。", exc, file=sys.stderr)
        sys.exit(2)
