"""Speech transport for S4. ASR text is private annotation evidence."""

import configparser
import io
import json
import os
import re
import struct
import unicodedata
import wave
from pathlib import Path
from urllib.parse import urlsplit

_WAV_LIMIT = 25 * 1024 * 1024
_JSON_LIMIT = 1024 * 1024


def _pcm(data):
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            n = wav.getnframes()
            size = n * wav.getsampwidth() * wav.getnchannels()
            if (
                wav.getcomptype() != "NONE"
                or wav.getnchannels() not in (1, 2)
                or not 1 <= wav.getsampwidth() <= 4
                or not 8000 <= wav.getframerate() <= 192000
                or not 0 < size <= len(data)
                or len(wav.readframes(n)) != size
            ):
                raise ValueError("empty, unsupported or truncated PCM WAV")
    except (wave.Error, EOFError, struct.error, RuntimeError):
        raise ValueError("invalid PCM WAV") from None


def _url(base, stage):
    base = base.rstrip("/")
    url = urlsplit(base)
    local = url.hostname in ("localhost", "127.0.0.1", "::1")
    if (
        not url.hostname
        or url.port == 0
        or re.search(r"[\s\\?#@]", base)
        or not (url.scheme == "https" or (local and url.scheme == "http"))
        or not url.path.endswith("/v1")
    ):
        raise ValueError("use HTTPS or loopback HTTP with a /v1 base URL and no credentials")
    return base + ("/audio/transcriptions" if stage == "asr" else "/audio/speech")


class Speech:
    def __init__(self, config: Path, budget):
        self.budget = budget
        self.cfg = configparser.ConfigParser(interpolation=None)
        try:
            with Path(config).open(encoding="utf-8-sig") as f:
                self.cfg.read_file(f)
        except configparser.Error:
            raise ValueError("invalid speech configuration") from None
        for stage, option in (("asr", "language"), ("tts", "voice")):
            allowed = {"model", "base_url", "api_key_env", "timeout_s", option}
            if stage in self.cfg and set(self.cfg[stage]) - allowed:
                raise ValueError(
                    f"unknown setting in [{stage}], keep credentials in the environment"
                )

    def validate(self):
        """Check both routes before sending any audio to either service."""
        for name in ("asr", "tts"):
            spec = self.cfg[name]
            _url(spec.get("base_url", ""), name)
            if not spec.get("model", "").strip() or spec.getint("timeout_s", 120) <= 0:
                raise ValueError(f"configure [{name}] model and timeout")
            if name == "tts" and not spec.get("voice", "").strip():
                raise ValueError("configure a preset voice in [tts]")
            key = spec.get("api_key_env", "")
            if key and (
                not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", key)
                or not re.fullmatch(r"[!-~]+", os.environ.get(key, ""))
            ):
                raise ValueError(f"missing or invalid [{name}] credential")

    def _post(self, stage, **body):
        import requests

        if stage not in self.cfg:
            raise ValueError(f"missing [{stage}] section")
        spec = self.cfg[stage]
        url = _url(spec.get("base_url", ""), stage)
        timeout = spec.getint("timeout_s", 120)
        if not spec.get("model") or timeout <= 0:
            raise ValueError(f"configure model and positive timeout_s in [{stage}]")
        headers = {"Accept-Encoding": "identity"}
        name = spec.get("api_key_env", "")
        key = ""
        if name:
            if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name):
                raise ValueError("api_key_env must name an environment variable")
            key = os.environ.get(name, "")
            if not re.fullmatch(r"[!-~]+", key):
                raise ValueError(f"missing or invalid [{stage}] credential")
            headers["Authorization"] = "Bearer " + key
        fields = body["data" if stage == "asr" else "json"]
        fields["model"] = spec["model"]
        if stage == "tts":
            if not spec.get("voice"):
                raise ValueError("configure a preset voice in [tts]")
            fields["voice"] = spec["voice"]
        elif spec.get("language"):
            fields["language"] = spec["language"]
        limit = _JSON_LIMIT if stage == "asr" else _WAV_LIMIT
        raw = bytearray()
        with requests.Session() as session:
            session.trust_env = False
            self.budget(stage)
            try:
                with session.post(
                    url,
                    headers=headers,
                    timeout=timeout,
                    allow_redirects=False,
                    stream=True,
                    **body,
                ) as response:
                    if response.status_code != 200:
                        raise RuntimeError(f"{stage} HTTP {response.status_code}, no retry")
                    for chunk in response.iter_content(65536):
                        if len(raw) + len(chunk) > limit:
                            raise ValueError(f"{stage} response too large")
                        raw.extend(chunk)
            except requests.RequestException:
                raise RuntimeError(f"{stage} request failed, no retry") from None
        if len(key) >= 8 and key.encode() in raw:
            raise RuntimeError("withheld unsafe speech response")
        return bytes(raw)

    def transcribe(self, wav: Path) -> str:
        with Path(wav).open("rb") as f:
            data = f.read(_WAV_LIMIT + 1)
        if len(data) > _WAV_LIMIT:
            raise ValueError("ASR clip exceeds 25 MiB")
        _pcm(data)
        raw = self._post(
            "asr",
            data={"response_format": "json"},
            files={"file": ("audio.wav", data, "audio/wav")},
        )
        try:
            result = json.loads(raw)
        except (ValueError, RecursionError):
            raise ValueError("invalid ASR response") from None
        if not isinstance(result, dict) or not isinstance(result.get("text"), str):
            raise ValueError("expected ASR JSON with a text string")
        return result["text"].strip()

    def synthesize(self, text: str, wav: Path) -> None:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty speech input")
        data = self._post("tts", json={"input": text, "response_format": "wav"})
        _pcm(data)
        Path(wav).write_bytes(data)


_NUMBERS = dict(
    enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen".split()
    )
)
_NUMBERS.update(
    {
        i * 10: name
        for i, name in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)
    }
)
_CARDINALS = {name: str(i) for i, name in _NUMBERS.items()}
_CARDINALS.update(
    {f"{_NUMBERS[i]} {_NUMBERS[j]}": str(i + j) for i in range(20, 100, 10) for j in range(1, 10)}
)
_NUMBER = re.compile(r"\b(?:" + "|".join(reversed(_CARDINALS)).replace(" ", r"[- ]") + r")\b")


def _tokens(text):
    # Preserve signs, decimal points, units, contractions, order and all content words.
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'").replace("−", "-")
    text = _NUMBER.sub(lambda m: _CARDINALS[m[0].replace("-", " ")], " ".join(text.split()))
    text = re.sub(r"(?<=\d) point (?=\d)", ".", text)
    text = re.sub(r"(?<!\d)\.(?=\d)", "0.", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+(?:'[^\W\d_]+)*|[^\s.,;!?，。！？、]", text)


def verify_readback(text: str, transcript: str) -> None:
    """Reject uncertain synthesized statements instead of accepting fuzzy similarity."""
    if not isinstance(text, str) or not isinstance(transcript, str):
        raise ValueError("invalid readback")
    tokens = _tokens(text)
    if not any(t[0].isalnum() for t in tokens) or tokens != _tokens(transcript):
        raise ValueError("speech readback mismatch, requires review")
