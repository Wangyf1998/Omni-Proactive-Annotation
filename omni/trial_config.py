"""Non-secret, editable six-role pilot settings. No network or credentials here."""
import configparser
import io
import re
from dataclasses import dataclass

ROLES = ("miner", "extractor", "constructor", "visual", "audio", "critic")
CAP = 200
ASR = "qwen-audio-3.0-asr-flash"


@dataclass
class Trial:
    models: dict
    routes: dict
    scenes: tuple
    max_calls: int
    workers: int
    language: str = "zh"  # Historical trial configurations and replays.

    def serialize(self):
        # Forward only validated data to the server, never free-text comments.
        cfg = configparser.ConfigParser(interpolation=None)
        cfg["models"] = self.models
        cfg["routes"] = self.routes
        cfg["trial"] = {"scenes": ",".join(self.scenes), "language": self.language,
                        "max_calls": str(self.max_calls), "workers": str(self.workers)}
        out = io.StringIO()
        cfg.write(out)
        return out.getvalue()


def parse(text, *, default_language="zh"):
    cfg = configparser.ConfigParser(interpolation=None, empty_lines_in_values=False)
    try:
        cfg.read_string(text.lstrip("\ufeff"))
    except configparser.Error:
        raise ValueError("models.ini 格式错误，请检查分区、重复字段和等号。") from None
    expected = {"models": ROLES, "routes": ROLES, "trial": ("scenes", "max_calls", "workers")}
    if set(cfg.sections()) != set(expected) or cfg.defaults():
        raise ValueError("只允许 models、routes 和 trial 三个分区。")
    if "language" in cfg["trial"]:
        expected["trial"] += ("language",)
    for section, fields in expected.items():
        if set(cfg[section]) != set(fields):
            raise ValueError(f"[{section}] 要求的字段为 {', '.join(fields)}。")
    models, routes = dict(cfg["models"]), dict(cfg["routes"])
    missing = [k for k in ROLES if not models[k]]
    if missing:
        raise ValueError("请填写 models.ini 中的 " + "、".join(missing) + "。未发送请求。")
    for k, name in models.items():
        if routes[k] not in {"text", "media", "gemini", "gateway_gemini"}:
            raise ValueError(f"{k} 的接口只支持 text / media / gemini / gateway_gemini。")
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:@+-]{0,190}", name)
                or name.startswith(("sk-", "AIza", "sk_", "http:", "https:"))):
            raise ValueError(f"{k} 只填模型 ID，不加引号、网址或密钥。")
        if routes[k] in {"gemini","gateway_gemini"} and not re.fullmatch(r"(?:models/)?gemini-[\w.-]+", name):
            raise ValueError(f"{k} 使用 Gemini 协议时应填写 Gemini 模型 ID。")
    if models["audio"] != ASR and re.search(r"(scribe[_-]v|whisper|captioner|filetrans|[-_]asr(?:$|[-_])|transcribe)", models["audio"], re.I):
        raise ValueError("audio 需能按提示返回 JSON 的音频理解模型，当前未接专用转写或异步打标协议。")
    trial = cfg["trial"]
    scenes = tuple(s.strip().upper() for s in trial["scenes"].split(","))
    if len(set(scenes)) != len(scenes) or not set(scenes) <= {"S1", "S2", "S3", "S4"}:
        raise ValueError("scenes 仅允许 S1 到 S4，用半角逗号分隔且不能重复。")
    try:
        limit, workers = int(trial["max_calls"]), int(trial["workers"])
    except ValueError:
        raise ValueError("max_calls 和 workers 必须是整数。") from None
    if not 1 <= limit <= CAP or not 1 <= workers <= 8:
        raise ValueError("max_calls 可填 1 到 200，workers 可填 1 到 8。")
    language = trial.get("language", default_language)
    if language not in {"en", "zh"}:
        raise ValueError("[trial] language must be en or zh")
    return Trial(models, routes, scenes, limit, workers, language)
