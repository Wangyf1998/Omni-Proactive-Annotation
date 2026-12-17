"""Build or start the vLLM command for a selected local evaluation profile."""

import argparse
import configparser
import importlib.util
import os
import shlex
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


def command(section, turn_config=None):
    url = urlsplit(section["base_url"])
    kind = section["protocol"]
    if (
        kind not in {"qwen-av", "minicpm-av", "judge"}
        or url.hostname != "127.0.0.1"
        or not url.port
    ):
        raise ValueError("only local 127.0.0.1 vLLM profiles can be started")
    args = ["vllm", "serve", section["model"], "--host", "127.0.0.1", "--port", str(url.port)]
    if kind != "judge":
        args += ["--omni"]
    if kind == "minicpm-av":
        if not turn_config:
            spec = importlib.util.find_spec("vllm_omni")
            if spec and spec.origin:
                turn_config = Path(spec.origin).parent / "deploy/minicpmo_4_5_turn.yaml"
        if not turn_config or not turn_config.is_file():
            raise ValueError("supply --turn-config from the matching vllm-omni checkout")
        args += ["--deploy-config", str(turn_config), "--trust-remote-code"]
    return args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile")
    p.add_argument(
        "--config",
        type=Path,
        default=ROOT
        / ("eval.local.ini" if (ROOT / "eval.local.ini").is_file() else "eval.example.ini"),
    )
    p.add_argument("--turn-config", type=Path)
    p.add_argument(
        "--start", action="store_true", help="actually run the server. Default is to print only"
    )
    args, extra = p.parse_known_args()
    config = configparser.ConfigParser(interpolation=None)
    with args.config.open(encoding="utf-8-sig") as f:
        config.read_file(f)
    try:
        cmd = command(config[args.profile], args.turn_config)
    except (ValueError, KeyError) as exc:
        p.error(str(exc))
    if extra[:1] == ["--"]:
        extra = extra[1:]
    cmd += extra
    if args.start:
        os.execvp("vllm", cmd)
    print(shlex.join(cmd))


if __name__ == "__main__":
    main()
