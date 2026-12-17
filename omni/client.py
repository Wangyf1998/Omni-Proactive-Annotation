"""One stateless HTTPS request per call. No API discovery, fallback models or retries."""

import base64
import io
import json
import math
import re
import subprocess
import wave
from pathlib import Path
from urllib.parse import urlsplit

if __package__:
    from .settings import FORMATS
else:
    from settings import FORMATS


class ClientError(RuntimeError):
    """A provider or transport failure safe to display without request details."""


def _unique(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError("Duplicate response key")
        d[k] = v
    return d


def _finite(s):
    n = float(s)
    if not math.isfinite(n):
        raise ValueError("Non-finite response value")
    return n


def _object(data):
    try:
        obj = json.loads(
            data, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite
        )
        return obj if isinstance(obj, dict) else None
    except (TypeError, ValueError, RecursionError):
        return None


def parse_response(raw: bytes) -> dict | None:
    """Extract exactly one model JSON object, rejecting refusals and truncated answers."""
    doc = _object(raw)
    if not doc or "error" in doc:
        return None
    try:
        if "choices" in doc:
            (choice,) = doc["choices"]
            message = choice["message"]
            if message.get("refusal") or choice.get("finish_reason") not in (None, "stop"):
                return None
            content = message["content"]
            if isinstance(content, list):
                content = "".join(
                    p["text"] for p in content if p.get("type") in ("text", "output_text")
                )
        else:
            (candidate,) = doc["candidates"]
            if candidate.get("finishReason") not in (None, "STOP"):
                return None
            content = "".join(
                p["text"]
                for p in candidate["content"]["parts"]
                if "text" in p and not p.get("thought")
            )
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    if not isinstance(content, str):
        return None
    content = content.strip()
    block = re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", content, re.I | re.S)
    return _object(block[1] if block else content)


def _base(url, native):
    if not isinstance(url, str) or re.search(r"[\x00-\x20\\?#@]", url):
        raise ValueError("Use an HTTPS base URL without credentials, query or fragment")
    try:
        u = urlsplit(url)
        valid = (
            u.scheme == "https"
            and u.hostname
            and u.port != 0
            and re.fullmatch(r"[a-zA-Z0-9/._~-]*", u.path)
            and not set(u.path.split("/")) & {".", ".."}
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("Invalid HTTPS API base")
    base = url.rstrip("/")
    if native:
        if base.endswith("/chat/completions"):
            raise ValueError("Configure the native generateContent API base")
        return base if u.path.strip("/") else base + "/v1beta"
    if not u.path.strip("/"):
        base += "/v1"
    return base if base.endswith("/chat/completions") else base + "/chat/completions"


def _b64(data):
    return base64.b64encode(data).decode("ascii")


def _media(path, ffmpeg, audio, limit):
    p = Path(path)
    if p.suffix.lower() != ".mp4" or not p.is_file() or not 0 < p.stat().st_size <= limit:
        raise ValueError("Expected a nonempty MP4 within max_media_mb")
    clip = p.read_bytes()
    if len(clip) > limit or clip[4:8] != b"ftyp":
        raise ValueError("Invalid or oversized MP4")
    # Only consume the supplied clip. Decode initial samples of both streams for
    # video mode, or require video and export its entire paired audio in WAV mode.
    cmd = [
        str(ffmpeg),
        "-nostdin",
        "-loglevel",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file",
        "-threads",
        "2",
        "-i",
        str(p.resolve()),
        "-map",
        "0:v:0",
    ]
    if audio:
        cmd += [
            "-t",
            "0.2",
            "-f",
            "null",
            "-",
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "pipe:1",
        ]
    else:
        cmd += ["-map", "0:a:0", "-t", "0.2", "-f", "null", "-"]
    try:
        pcm = subprocess.run(cmd, capture_output=True, check=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        raise ValueError("FFmpeg must decode video and original audio") from None
    if not audio:
        return _b64(clip), None
    if not pcm or len(clip) + len(pcm) + 44 > limit:
        raise ValueError("Empty audio or combined MP4 and WAV exceed max_media_mb")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", ""))
        writer.writeframes(pcm)
    return _b64(clip), _b64(buf.getvalue())


class Client:
    def __init__(
        self,
        base_url,
        api_key,
        *,
        media_format="video_url",
        timeout_s=180,
        max_media_mb=18,
        ffmpeg="ffmpeg",
        post=None,
    ):
        if media_format not in FORMATS:
            raise ValueError("Unknown media_format")
        if not isinstance(api_key, str) or not re.fullmatch(r"[!-~]+", api_key):
            raise ValueError("Missing or invalid API key")
        if not all(
            type(x) in (float, int) and math.isfinite(x) and x > 0
            for x in (timeout_s, max_media_mb)
        ):
            raise ValueError("Expected positive timeout_s and max_media_mb")
        self._native = media_format == "gemini_inline"
        self._url = _base(base_url, self._native)
        self._key = api_key
        self._audio = media_format == "video_url+audio"
        self._embedded = media_format == "video_url+embedded_audio"
        self._max = int(max_media_mb * 1024 * 1024)
        self._timeout, self._ffmpeg, self._post = timeout_s, ffmpeg, post

    def __call__(self, model, text, media=None):
        if not isinstance(model, str) or not model.strip() or model != model.strip():
            raise ValueError("Set a model ID before calling the API")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Missing stage prompt")
        url = self._url
        if self._native:
            name = model.removeprefix("models/")
            if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name):
                raise ValueError("Invalid generateContent model ID")
            url += "/models/" + name + ":generateContent"
        if media is not None:
            video, wav = _media(media, self._ffmpeg, self._audio, self._max)
        if self._native:
            headers = {"x-goog-api-key": self._key}
            parts = [{"text": text}]
            if media is not None:
                parts.insert(0, {"inlineData": {"mimeType": "video/mp4", "data": video}})
            payload = {
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"responseMimeType": "application/json"},
            }
        else:
            headers = {"Authorization": "Bearer " + self._key}
            content = text
            if media is not None:
                content = [
                    {"type": "text", "text": text},
                    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + video}},
                ]
                if wav:
                    content.append(
                        {"type": "input_audio", "input_audio": {"data": wav, "format": "wav"}}
                    )
            payload = {"model": model, "messages": [{"role": "user", "content": content}]}
            if media is not None and self._embedded:
                payload["mm_processor_kwargs"] = {"use_audio_in_video": True}
        post = self._post
        if post is None:
            import requests

            post = requests.post
        try:
            response = post(
                url, headers=headers, json=payload, timeout=self._timeout, allow_redirects=False
            )
            raw, status = bytes(response.content), int(response.status_code)
        except Exception:
            raise ClientError("HTTPS API request failed. No retry was attempted.") from None
        if len(self._key) >= 8 and self._key.encode() in raw:
            raise ClientError("Response withheld because it contains a credential")
        doc = (_object(raw) or {}) if status == 200 else {}
        rid = response.headers.get("x-request-id") or doc.get("id") or doc.get("responseId")
        if (
            not isinstance(rid, str)
            or not re.fullmatch(r"[\w.:/-]{1,200}", rid)
            or (len(self._key) >= 8 and self._key in rid)
        ):
            rid = None
        usage = doc.get("usage", doc.get("usageMetadata", {}))
        return {
            "status": status,
            "raw": raw,
            "provider_id": rid,
            "usage": usage if isinstance(usage, dict) else {},
            "json": parse_response(raw) if status == 200 else None,
        }
