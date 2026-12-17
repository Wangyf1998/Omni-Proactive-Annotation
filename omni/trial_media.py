"""Single-modality observations of an already trimmed MP4, one request per role."""

import io
import math
import re
import subprocess
import wave
from pathlib import Path

from .client import Client, _b64, _object
from .trial_config import ASR


def _transcript(raw, language="zh"):
    """Keep gateway transcripts unaligned unless the provider supplies timing."""
    doc = _object(raw) or {}
    if "error" in doc or doc.get("code") and not doc.get("output"):
        return None
    output = doc.get("output") or {}
    sentence = output.get("sentence") or {}
    text = output.get("text", sentence.get("text", doc.get("text")))
    if "choices" in doc:
        choices = doc["choices"]
        if len(choices) != 1 or choices[0].get("finish_reason") not in ("stop", None):
            return None
        message = choices[0].get("message") or {}
        if message.get("refusal"):
            return None
        text = message.get("content")
        if isinstance(text, list):
            pieces = [item.get("text") for item in text if isinstance(item, dict)
                      and isinstance(item.get("text"), str)]
            text = "".join(pieces) if pieces else None
    if not isinstance(text, str):
        return None
    return dict(mode="speech_only", transcript=text.strip(),
                words_ms=sentence.get("words") or [], facts=[], ongoing_actions=[],
                unknown_facts=["Speech transcript only. Environmental sounds were not checked. "
                               "No transcript does not imply silence." if language == "en" else
                               "仅有人声转写，环境声和非语音动作未独立分析。无转写不代表无声。"])


def _decode(cmd, *options):
    try:
        return subprocess.run(
            [*cmd, *options], capture_output=True, check=True, timeout=120
        )
    except (OSError, subprocess.SubprocessError):
        raise ValueError("Cannot decode the requested prefix track") from None


def _wav(cmd, limit):
    pcm = _decode(
        cmd, "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1",
    ).stdout
    if not pcm or len(pcm) % 2 or len(pcm) + 44 > limit:
        raise ValueError("Invalid or oversized audio prefix")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(pcm)
    return _b64(buf.getvalue())


def _frames(cmd, limit):
    # Select actual presentation timestamps, even on variable-frame-rate recordings.
    video = [*cmd, "-map", "0:v:0", "-an"]
    log = _decode(
        video, "-loglevel", "info", "-vf", "showinfo=checksum=0", "-f", "null", "-"
    ).stderr
    stamps = [
        (int(index), float(t))
        for index, t in re.findall(
            rb"showinfo[^\r\n]*?\bn:\s*(\d+)\s+pts:\s*-?\d+\s+pts_time:\s*([0-9.eE+-]+)",
            log,
        )
    ]
    if not stamps or any(not math.isfinite(t) or t < 0 for _, t in stamps):
        raise ValueError("Invalid or missing frame timestamps")
    start, end = stamps[0][1], stamps[-1][1]
    n = min(len(stamps), 24, max(2, math.ceil(2 * (end - start)) + 1))
    targets = [start + i * (end - start) / max(1, n - 1) for i in range(n)]
    selected = sorted({min(stamps, key=lambda s: abs(s[1] - t)) for t in targets})
    expr = "+".join(f"eq(n,{i})" for i, _ in selected)
    out = _decode(
        video, "-vf", f"select='{expr}',scale='trunc(min(iw,640)/2)*2':-2",
        "-map_metadata", "-1", "-fps_mode", "passthrough", "-threads", "1", "-c:v", "mjpeg",
        "-flags:v", "+bitexact", "-q:v", "3", "-f", "image2pipe", "pipe:1",
    ).stdout
    frames = re.findall(rb"\xff\xd8.*?\xff\xd9", out, re.S)
    if len(frames) != len(selected) or len(out) > limit or b"".join(frames) != out:
        raise ValueError("Invalid or oversized JPEG frame sequence")
    return [(t, _b64(frame)) for (_, t), frame in zip(selected, frames)]


def observe(*, role, path, prompt, model, base_url, api_key, ffmpeg, timeout_s,
            max_media_mb, native=False, post=None, language="zh"):
    """Send only sampled JPEGs or a mono PCM WAV. Never send the MP4 or its filename."""
    if role not in ("audio", "visual"):
        raise ValueError("Expected role audio or visual")

    # Use the existing client's URL validation, single POST, redaction and JSON parser.
    speech_only = role == "audio" and model == ASR
    def attach(url, **kwargs):
        body = kwargs["json"]
        if speech_only:
            body["messages"][0]["content"] = parts
        elif native:
            body["contents"][0]["parts"].extend(parts)
        else:
            body["messages"][0]["content"] = [{"type": "text", "text": prompt}, *parts]
        if post is not None:
            return post(url, **kwargs)
        import requests

        return requests.post(url, **kwargs)

    client = Client(
        base_url, api_key, media_format="gemini_inline" if native else "video_url",
        timeout_s=timeout_s, max_media_mb=max_media_mb, ffmpeg=ffmpeg, post=attach,
    )
    limit = int(max_media_mb * 1024 * 1024)
    try:
        prefix = Path(path).resolve(strict=True)
        valid = prefix.suffix.lower() == ".mp4" and prefix.is_file()
        if valid:
            with prefix.open("rb") as stream:
                valid = stream.read(8)[4:] == b"ftyp"
    except (OSError, RuntimeError):
        valid = False
    if not valid:
        raise ValueError("Expected an existing MP4 prefix")
    cmd = [
        str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
        "-protocol_whitelist", "file", "-threads", "2", "-f", "mov", "-i", str(prefix),
        "-sn", "-dn",
    ]
    parts = []
    if role == "audio":
        data = _wav(cmd, limit)
        if speech_only:
            parts.append({"type": "input_audio", "input_audio": {
                "data": "data:audio/wav;base64," + data, "format": "wav"}})
        elif native:
            parts.append({"inlineData": {"mimeType": "audio/wav", "data": data}})
        else:
            parts.append({"type": "input_audio", "input_audio": {"data": data, "format": "wav"}})
    else:
        for stamp, data in _frames(cmd, limit):
            label = (f"Frame time from prefix start {stamp:.3f} s" if language == "en"
                     else f"画面时间（相对前缀起点） {stamp:.3f} s")
            if native:
                parts.append({"text": label})
                parts.append({"inlineData": {"mimeType": "image/jpeg", "data": data}})
            else:
                parts.append({"type": "text", "text": label})
                url = "data:image/jpeg;base64," + data
                parts.append({"type": "image_url", "image_url": {"url": url}})
    result = client(model, prompt)
    if speech_only and result["status"] == 200:
        result["json"] = _transcript(result["raw"], language)
    return result
