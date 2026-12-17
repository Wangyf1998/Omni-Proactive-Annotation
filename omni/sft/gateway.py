"""Stateless OpenAI-compatible Chat Completions. No auto-discovery or automatic retry."""

import configparser
import os
import re
from dataclasses import asdict, dataclass
from threading import Lock
from urllib.parse import urlsplit

import requests

from ..client import _media, parse_response

STAGES = ("evidence", "interaction")
MODES = ("video_url+embedded_audio", "video_url+audio", "video_url+wemm", "video_url")


def endpoint(base):
    base = base.rstrip("/")
    url = urlsplit(base)
    local = url.hostname in ("localhost", "127.0.0.1", "::1")
    if (
        not url.hostname
        or url.port == 0
        or re.search(r"[\s\\?#@]", base)
        or not (url.scheme == "https" or (local and url.scheme == "http"))
    ):
        raise ValueError("use HTTPS or a loopback HTTP address without credentials")
    if not url.path:
        base += "/v1"
    return base if base.endswith("/chat/completions") else base + "/chat/completions"


@dataclass(frozen=True)
class Route:
    url: str
    model: str
    key_env: str = ""
    media_format: str = ""
    max_media_mb: int = 32
    max_tokens: int = 4096
    timeout_s: int = 180
    json_mode: bool = False

    def identity(self):
        settings = asdict(self)
        for name in ("key_env", "timeout_s", "max_media_mb"):
            settings.pop(name)
        return settings

    def headers(self):
        if not self.key_env:
            return {}
        value = os.environ.get(self.key_env)
        if not value or not value.strip():
            raise ValueError("missing API key environment variable " + self.key_env)
        return {"Authorization": "Bearer " + value}


def load_config(path, stages=STAGES, overrides=None):
    cfg = configparser.ConfigParser(interpolation=None)
    with path.open(encoding="utf-8-sig") as f:
        cfg.read_file(f)
    routes = {}
    for stage in stages:
        section = cfg[stage]
        for field in ("model", "base_url", "api_key_env", "media_format"):
            key = f"{stage}_{field}"
            value = (overrides or {}).get(key) or os.environ.get("SFT_" + key.upper())
            if value:
                section[field] = value
        keys = {"base_url", "model", "api_key_env", "timeout_s", "max_tokens", "json_mode"}
        if stage == "evidence":
            keys.update({"media_format", "max_media_mb"})
        if set(section) - keys:
            raise ValueError(f"unknown setting in [{stage}], store keys in environment variables")
        fmt = section.get("media_format", "")
        if stage == "evidence" and fmt == "auto":
            model = section["model"].lower()
            if "wemm" in model:
                fmt = "video_url+wemm"
            elif "qwen" in model and "omni" in model:
                fmt = "video_url+embedded_audio"
            else:
                raise ValueError("set --evidence-media-format for this model alias")
        if stage == "evidence" and fmt not in MODES:
            raise ValueError("choose a supported media_format")
        route = Route(
            endpoint(section["base_url"]),
            section["model"],
            section.get("api_key_env", ""),
            fmt,
            section.getint("max_media_mb", 32),
            section.getint("max_tokens", 4096),
            section.getint("timeout_s", 180),
            section.getboolean("json_mode", False),
        )
        if not route.model or min(route.max_tokens, route.max_media_mb, route.timeout_s) <= 0:
            raise ValueError(f"fill in model and positive limits for [{stage}]")
        if route.key_env and not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", route.key_env):
            raise ValueError("api_key_env must name an environment variable")
        route.headers()
        routes[stage] = route
    return routes


def request_body(route, prompt, content, clips, ffmpeg):
    body = {"model": route.model, "temperature": 0, "max_tokens": route.max_tokens, "stream": False}
    if route.json_mode:
        body["response_format"] = {"type": "json_object"}
    if clips:
        if route.media_format not in MODES:
            raise ValueError("this role cannot receive media")
        separate = route.media_format == "video_url+audio"
        remaining = route.max_media_mb * 1024 * 1024
        parts = [{"type": "text", "text": content}]
        for i, path in enumerate(clips, 1):
            mp4, audio = _media(path, ffmpeg, separate, remaining)
            parts.append({"type": "text", "text": f"clip {i}"})
            video = {"url": "data:video/mp4;base64," + mp4}
            if route.media_format == "video_url+wemm":
                video.update(use_audio=True, fps=2, max_frames=128)
                body["chat_template_kwargs"] = {"enable_thinking": False}
            parts.append({"type": "video_url", "video_url": video})
            if audio:
                parts.append(
                    {"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}}
                )
            remaining -= path.stat().st_size + (len(audio) * 3 // 4 if audio else 0)
        if route.media_format == "video_url+embedded_audio":
            body["mm_processor_kwargs"] = {"use_audio_in_video": True}
        content = parts
    body["messages"] = [{"role": "system", "content": prompt}, {"role": "user", "content": content}]
    return body


class Gateway:
    def __init__(self, routes, max_calls, ffmpeg):
        self.routes, self.max_calls, self.ffmpeg = routes, max_calls, ffmpeg
        self.lock = Lock()
        self.calls = dict.fromkeys(routes, 0)

    def generate(self, stage, prompt, content, clips):
        with self.lock:
            if sum(self.calls.values()) >= self.max_calls:
                raise RuntimeError("batch request limit reached")
        route = self.routes[stage]
        if bool(clips) != (stage == "evidence"):
            raise ValueError("wrong media access for stage")
        headers = route.headers()
        body = request_body(route, prompt, content, clips, self.ffmpeg)
        with self.lock:
            if sum(self.calls.values()) >= self.max_calls:
                raise RuntimeError("batch request limit reached")
            self.calls[stage] += 1
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.post(
                    route.url,
                    headers=headers,
                    json=body,
                    timeout=route.timeout_s,
                    allow_redirects=False,
                )
        except requests.RequestException:
            raise RuntimeError("request failed, no automatic retry") from None
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}, no automatic retry")
        raw = response.content
        secret = headers.get("Authorization", "").removeprefix("Bearer ")
        if len(secret) >= 8 and secret.encode() in raw:
            raise RuntimeError("withheld unsafe response")
        result = parse_response(raw)
        if result is None:
            raise RuntimeError("expected a complete Chat Completions JSON object")
        return result
