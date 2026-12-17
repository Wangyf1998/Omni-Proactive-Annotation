"""Validated job settings. Never execute or export the shell configuration."""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
from pathlib import Path

TEXT = ("screen", "task", "judge")
HARD_MAX_CALLS = 28
MEDIA = ("verify", "prefix", "inquiry", "use")
STAGES = ("screen", "task", "verify", "prefix", "inquiry", "use", "judge")
SCENES = ("S1", "S2", "S3", "S4")
FORMATS = ("video_url", "video_url+audio", "video_url+embedded_audio", "gemini_inline")
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("JSON 存在重复字段")
        out[key] = value
    return out


def load_config(file):
    file = Path(file).resolve()
    cfg = json.loads(file.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_pairs)
    if isinstance(cfg, dict) and isinstance(cfg.get("api"), dict):
        cfg["api"].setdefault("media_base_url_env", "")
        cfg["api"].setdefault("media_api_key_env", "")
    for section, fields in {
        "models": STAGES,
        "api": (
            "env_file",
            "base_url_env",
            "api_key_env",
            "media_base_url_env",
            "media_api_key_env",
            "media_format",
            "timeout_s",
            "max_media_mb",
        ),
        "paths": ("pool", "runs", "work", "ffmpeg"),
        "sampling": ("batch_per_scene", "rounds", "seed", "max_calls"),
    }.items():
        if (
            not isinstance(cfg, dict)
            or not isinstance(cfg.get(section), dict)
            or set(cfg[section]) != set(fields)
        ):
            raise ValueError(f"配置中 {section} 需要且仅允许 {', '.join(fields)}")
    if set(cfg) != {"models", "api", "paths", "sampling"}:
        raise ValueError("配置包含未知字段，请与 config.json 比对")
    for stage, model in cfg["models"].items():
        if not isinstance(model, str) or (
            model.strip()
            and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:@+-]{0,190}", model.strip())
        ):
            raise ValueError(f"models.{stage} 应填写模型 ID 字符串或留空")
        cfg["models"][stage] = model.strip()
    api = cfg["api"]
    extra = ("media_base_url_env", "media_api_key_env")
    if any(api[k] != "" for k in extra):
        if not all(api[k] for k in extra):
            raise ValueError("独立音视频接口须同时设置 media_base_url_env 和 media_api_key_env")
    else:
        extra = ()
    for key in ("base_url_env", "api_key_env", *extra):
        if not isinstance(api[key], str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", api[key]):
            raise ValueError(f"api.{key} 应填写环境变量名")
    if (
        api["api_key_env"] == api["base_url_env"]
        or api["media_format"] not in FORMATS
        or (extra and len({api[k] for k in ("base_url_env", "api_key_env", *extra)}) != 4)
    ):
        raise ValueError("接口变量需不同，media_format 可选 " + ", ".join(FORMATS))
    sampling = cfg["sampling"]
    if not isinstance(sampling["seed"], str) or not sampling["seed"].strip():
        raise ValueError("seed 应为非空字符串")
    for opt, key in [
        (api, "timeout_s"),
        (api, "max_media_mb"),
        (sampling, "batch_per_scene"),
        (sampling, "rounds"),
        (sampling, "max_calls"),
    ]:
        if type(opt[key]) is not int or opt[key] < 1:
            raise ValueError(f"{key} 必须是正整数")
    if sampling["max_calls"] > HARD_MAX_CALLS:
        raise ValueError(f"sampling.max_calls 不能超过 {HARD_MAX_CALLS}")
    for sec, key in [(api, "env_file")] + [(cfg["paths"], k) for k in cfg["paths"]]:
        s = sec[key]
        if not isinstance(s, str) or not s.strip():
            raise ValueError(f"{key} 需要路径")
        if key == "ffmpeg" and s == "auto":
            continue
        sec[key] = str((file.parent / Path(s).expanduser()).resolve())
    return cfg


def missing_models(mapping):
    return [k for k in STAGES if not isinstance(mapping.get(k), str) or not mapping[k].strip()]


def validate_models(mapping):
    missing = missing_models(mapping)
    if missing:
        raise ValueError("尚未填写标注模型 " + ", ".join(missing) + "。已停止，未发出请求。")
    if set(mapping) != set(STAGES):
        raise ValueError("模型配置包含未知阶段")


def provider_options(api):
    """Default to the shared endpoint. Separate credentials when the two gateways differ."""
    if not api.get("media_base_url_env"):
        return [api]
    return [
        dict(api, media_format="video_url"),
        dict(api, base_url_env=api["media_base_url_env"], api_key_env=api["media_api_key_env"]),
    ]


def api_credentials(api):
    """Read just the two named assignments. Existing process variables take precedence."""
    names = (api["base_url_env"], api["api_key_env"])
    found = {k: os.environ[k] for k in names if os.environ.get(k)}
    file = Path(api["env_file"])
    if len(found) < 2 and file.is_file():
        with file.open(encoding="utf-8-sig") as lines:
            for line in lines:
                match = re.match(r"^\s*(?:export\s+)?([a-zA-Z_][a-zA-Z_0-9]*)\s*=(.*)$", line)
                if not match or match[1] not in names or os.environ.get(match[1]):
                    continue
                try:
                    tokens = shlex.split(match[2], comments=True, posix=True)
                except ValueError:
                    raise ValueError(f"{match[1]} 引号不匹配") from None
                if (
                    len(tokens) != 1
                    or not tokens[0]
                    or "$(" in tokens[0]
                    or chr(96) in tokens[0]
                    or tokens[0].startswith("$")
                ):
                    raise ValueError(f"{match[1]} 需要字面值，或在启动前设置同名环境变量")
                found[match[1]] = tokens[0]
    if len(found) != 2:
        raise ValueError("尚未配置 " + ", ".join(k for k in names if k not in found))
    return tuple(found[k] for k in names)


def find_ffmpeg(configured):
    if configured != "auto":
        candidates = [configured]
    else:
        candidates = [os.getenv("FFMPEG"), shutil.which("ffmpeg")]
        # Existing BJ2080 binary. No packages are installed or imported from this environment.
        root = Path.home() / "works/omni-bench-eval/.venv/lib"
        candidates += sorted(
            root.glob("python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-*")
        )
    for s in candidates:
        if s and Path(s).is_file() and os.access(s, os.X_OK):
            return str(Path(s).resolve())
    raise ValueError("找不到 FFmpeg，请设置 paths.ffmpeg 或 FFMPEG")


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def read_pool(path):
    """Ensure source-specific locators and media/recording bounds before any paid call."""
    from .stream import _check_url

    records = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_pairs)
    if not isinstance(records, list) or not records:
        raise ValueError("候选池需为非空 JSON 数组")
    ids = set()
    for pos, r in enumerate(records):
        try:
            ident = r["id"]
            src = r["source"]
            if not ID.fullmatch(ident) or ident in ids or not ID.fullmatch(src["video"]):
                raise ValueError("重复或不合法的记录编号")
            ids.add(ident)
            db = src["dataset"]
            if db == "holo":
                if not (
                    type(src["offset"]) is int
                    and src["offset"] >= 512
                    and src["offset"] % 512 == 0
                    and type(src["bytes"]) is int
                    and src["bytes"] > 0
                ):
                    raise ValueError("归档偏移无效")
            elif db in {"hd_epic", "captaincook"}:
                _check_url(db, src["url"])
            else:
                raise ValueError("不支持的原片库")
            if r["stratum"] not in SCENES or not (
                _number(r["start"])
                and _number(r["end"])
                and 0 <= r["start"] < r["end"] <= r["start"] + 180
            ):
                raise ValueError("场景或时长无效")
            if not isinstance(r["events"], list) or not r["events"]:
                raise ValueError("缺少原始标注")
            valid = []
            for pos_event, (a, b, kind, s) in enumerate(r["events"]):
                if not (_number(a) and _number(b) and isinstance(kind, str) and isinstance(s, str)):
                    raise ValueError("事件字段无效")
                if b < a:
                    # Never manufacture timing by swapping the ends of a broken source annotation.
                    r.setdefault("excluded_intervals", []).append([pos_event, a, b])
                    continue
                valid.append([a, b, kind, s])
            if not valid:
                raise ValueError("没有起止时间有效的事件")
            r["events"] = valid
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise ValueError(f"候选池第 {pos + 1} 条校验失败，请检查来源、时间与 events") from e
    return records
