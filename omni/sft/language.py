"""Language checks are local. Do not translate or silently relabel model output."""

import hashlib
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def detector():
    from langdetect.detector_factory import PROFILES_DIRECTORY, DetectorFactory

    factory = DetectorFactory()
    factory.load_profile(PROFILES_DIRECTORY)
    factory.set_seed(0)
    return factory


def english(strings, field):
    """Reject non-Latin letters and flag longer non-English prose. Short labels are noisy."""
    parts = [x for x in strings if isinstance(x, str) and x.strip()]
    for part in parts:
        if any(c.isalpha() and "LATIN" not in unicodedata.name(c, "") for c in part):
            raise ValueError(f"English required in {field} (non-Latin text)")
    # Evaluate a collection for short replies, and check longer fields individually.
    for part in dict.fromkeys([" ".join(parts), *parts]):
        if len(re.findall(r"[A-Za-z]{2,}", part)) < 8:
            continue
        check = detector().create()
        check.append(part)
        scores = check.get_probabilities()
        if scores and scores[0].lang != "en" and scores[0].prob >= 0.90:
            raise ValueError(f"English required in {field} (likely {scores[0].lang})")


def check_candidate(case):
    english([case.focus, case.task_constraint], "candidate instructions")
    utterances = [e.get("words") for e in case.events]
    english(utterances, "source speech")
    for e in case.events:
        english([e.get(k) for k in ("verb", "obj", "speaker", "source_comment")], "source event")


def check_result(stage, data):
    if data.get("status") == "insufficient":
        english([data["reason"]], "reason")
    elif stage == "evidence":
        english([f["observation"] for f in data["facts"]] + data["limits"], "evidence")
        for fact in data["facts"]:
            english([fact["modality"], fact["id"]], "fact label")
    else:
        strings = [data[k] for k in ("goal", "slot", "ask", "direct_answer", "final_answer")]
        if data["feedback"]["format"] == "text":
            strings.append(data["feedback"]["payload"])
        english(strings + data["possibilities"], "interaction")


def english_demo(record):
    """Localize the four known, manually annotated fixtures only. Never translate a new case."""
    translations = json.loads(Path(__file__).with_name("holo_en.json").read_text("utf-8"))
    item = translations.get(record["video_id"])
    if item is None:
        return
    old = {k: v for k, v in record.items() if k.startswith("teacher_")}
    sha = hashlib.sha256(json.dumps(old, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if sha != item["teacher_sha256"]:
        return
    record["teacher_1_input"]["focus"] = item["focus"]
    record["teacher_2_input"]["task_constraint"] = item["task_constraint"]
    evidence = record["teacher_1_output"]
    evidence["limits"] = item["limits"]
    names = {
        "画面": "visual",
        "声画": "audiovisual",
        "语音": "speech",
        "环境音": "environmental_sound",
        "音频": "audio",
        "原标签": "source_annotation",
    }
    for fact in evidence["facts"]:
        fact["modality"] = names[fact["modality"]]
        fact["observation"] = item["observations"][fact["id"]]
    interaction = record["teacher_2_output"]
    for key in ("goal", "slot", "ask", "direct_answer", "final_answer", "possibilities"):
        interaction[key] = item[key]
    if interaction["feedback"]["format"] == "text":
        interaction["feedback"]["payload"] = item["payload"]
