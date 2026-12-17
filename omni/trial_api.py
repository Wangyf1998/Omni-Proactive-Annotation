"""Server-only dispatch for the isolated pilot. Every attempted call has a ledger slot."""
import datetime
import os
import threading

from . import client, pilot, settings
from .trial_language import HEADERS, RETRY, SEPARATORS
from .trial_media import observe
from .trial_config import ASR


def endpoints(spec, cfg):
    # Credentials come only from the server. No URLs can be supplied by the model file.
    providers = settings.provider_options(cfg["api"])
    dest = {}
    for role, route in spec.routes.items():
        if route == "gemini":
            base = "https://generativelanguage.googleapis.com/v1beta"
            key = os.getenv("GEMINI_API_KEY")
            if not key:
                raise ValueError("服务器未设置 GEMINI_API_KEY。可改用已配置的兼容网关。")
            fmt = "gemini_inline"
        else:
            opt = providers[0 if route == "text" else -1]
            base, key = settings.api_credentials(opt)
            fmt = opt["media_format"] if route == "media" else "video_url"
            if route == "gateway_gemini":
                # Keep the configured gateway origin. Never fall back to a different provider.
                if not base.rstrip("/").endswith("/v1"):
                    raise ValueError("gateway_gemini 要求现有媒体网关路径以 /v1 结尾。")
                base, fmt = base.rstrip("/")[:-3]+"/v1beta", "gemini_inline"
        client.Client(base, key, media_format=fmt)
        dest[role] = (base, key, fmt)
    return dest


def invoke(spec, cfg, dest, ffmpeg, role, prompt, media):
    import requests

    base, key, fmt = dest[role]
    model = spec.models[role]
    opts = dict(ffmpeg=ffmpeg, timeout_s=cfg["api"]["timeout_s"],
                max_media_mb=cfg["api"]["max_media_mb"])
    if role in ("visual", "audio"):
        return observe(role=role, path=media, prompt=prompt, model=model, base_url=base,
                       api_key=key, native=fmt == "gemini_inline", language=spec.language, **opts)

    def post(url, **kwargs):
        if fmt != "gemini_inline" and model == "qwen3.8-omni-flash":
            kwargs["json"].update(modalities=["text"], reasoning_effort="low")
        return requests.post(url, **kwargs)

    return client.Client(base, key, media_format=fmt, post=post, **opts)(model, prompt, media)


class TrialFailure(Exception):
    def __init__(self, step, reason):
        self.step = step
        super().__init__(reason)


class BadFormat(TrialFailure):
    """Only a completed, non-refused but malformed structured response is retryable."""


def _format_only(res):
    doc = client._object(res.get("raw", b"")) or {}
    if doc.get("error") or doc.get("promptFeedback"):
        return False
    choices = doc.get("choices") or doc.get("candidates") or []
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return False
    answer = choices[0]
    if answer.get("finish_reason", answer.get("finishReason")) not in ("STOP", "stop"):
        return False
    msg = answer.get("message") or answer.get("content") or {}
    return isinstance(msg, dict) and not msg.get("refusal") and bool(msg.get("content") or msg.get("parts"))


class Ledger:
    def __init__(self, root, spec, remaining, invoke_model):
        self.dir = root / "requests"
        self.dir.mkdir()
        self.used = 0
        self.cap = min(remaining, spec.max_calls)
        self.models = spec.models
        self.language = spec.language
        self.invoke_model = invoke_model
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(spec.workers)
        self.blocked = False
        self.audio_confirmed = {}
        self.active = {}
        self.counts = {}
        self.format_retries = {}

    def available(self):
        with self.lock:
            return not self.blocked and self.used < self.cap

    def request(self, scene, role, step, prompt, inputs, media=None):
        try:
            return self._send(scene, role, step, prompt, inputs, media)
        except BadFormat:
            if step.endswith(("_repair", "_recheck")) or not self.available():
                raise
            self.format_retries.setdefault(scene, []).append(step)
            return self._send(scene, role, step+"_format", prompt+RETRY[self.language],
                              inputs, media)

    def _send(self, scene, role, step, prompt, inputs, media=None):
        if (role in {"visual", "audio", "extractor"}) != (media is not None):
            raise TrialFailure(step, "模型输入模态与岗位不一致。")
        text = HEADERS[self.language] + "\n" + prompt + SEPARATORS[self.language] + pilot.dump(inputs)
        sha = pilot.digest(media) if media else None
        with self.slots:
            with self.lock:
                if self.blocked or self.used >= self.cap:
                    raise TrialFailure(step, "接口不可用或预算已用完，已停止发送请求。")
                n = self.used + 1
                record = dict(scene=scene, role=role, step=step, model=self.models[role],
                              event_group_id=self.active.get(scene),
                              time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                              media_sha256=sha, prompt=None if role=="audio" and self.models[role]==ASR else text)
                with (self.dir / f"{n:03d}-request.json").open("x", encoding="utf-8") as f:
                    f.write(pilot.dump(record))
                self.used = n
                self.counts[scene] = self.counts.get(scene, 0) + 1
            print(f"[{n}/{self.cap}] {scene} {step}", flush=True)
            try:
                res = self.invoke_model(role, text, media)
            except Exception as exc:
                pilot.save(self.dir / f"{n:03d}-result.json", {"error": type(exc).__name__})
                raise TrialFailure(step, f"接口或媒体处理失败（{type(exc).__name__}）。") from None
            status, data = res["status"], res["json"]
            usage = res.get("usage") or {}
            pilot.save(self.dir / f"{n:03d}-result.json",
                       dict(status=status, parsed=data, usage=usage))
            if status in (401, 403, 429):
                with self.lock:
                    self.blocked = True
            if status != 200 or not isinstance(data, dict) or not data:
                if status == 200 and _format_only(res):
                    raise BadFormat(step, "模型响应的 JSON 格式无效。")
                raise TrialFailure(step, f"HTTP {status}，没有可用的 JSON 对象。")
            if role == "extractor" and step in ("extract", "extract_format"):
                count = (usage.get("prompt_tokens_details") or {}).get("audio_tokens")
                self.audio_confirmed[scene] = (isinstance(count, int) and count > 0) or any(
                    x.get("modality") == "AUDIO" and x.get("tokenCount", 0) > 0
                    for x in (usage.get("promptTokensDetails") or []) if isinstance(x, dict)
                )
            return data
