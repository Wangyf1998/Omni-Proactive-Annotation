"""Resolve source evidence IDs to clip-relative, half-open decision intervals."""

import math
from decimal import Decimal


# Pilot policy, not a measurement of a user's actual reaction time.
REACTION_SECONDS = 1.0
STEP_SECONDS = 0.001
_SINGLES = ("join_after", "trigger", "available", "deadline", "first_leak")
_LISTS = ("context", "truth")
_READY = ("context", "truth", "available")

ANCHOR_INSTRUCTION = """anchors 仅可逐字引用本次 evidence 表中系统分配的 EV_ 编号。不得自编编号、使用原始索引或填入秒数。
返回全部七个字段。context、truth 分别是非空的编号数组，各数组内部不重复。其余字段只填单个编号或 null。
{"join_after":null,"context":["系统编号"],"truth":["系统编号"],"trigger":null,"available":null,"deadline":null,"first_leak":null}
以上只示意字段类型，按下述场景要求替换占位符和空值。
context 只列接入后决策前必须掌握的证据。S3 必须包含已完成的操作，S4 至少包含两条不同的互斥证据。
truth 只列足以确定真实取值的证据。S1 必填 join_after，指历史操作结束且状态已合并的事件，truth 须在此前或同时结束。
S2–S4 的 join_after 必须为 null。trigger 指首次请求或主动检查，available 指结果最早可确定的证据。
S1 无实际核查时 trigger、available 可填 null。S2–S4 两者必填，truth 须在检查开始后、结果可知时或更早成立。
deadline 为依赖该事实的下游动作，first_leak 为提前透露答案的首个其他事件，缺失时填 null。
切点至少在必要上下文就绪后 0.001 秒，S3 还须在操作完成后。至首次核查、泄漏、操作截止或片尾须留出至少 1 秒，接入和决策不可截断语句。"""


def _seconds(value):
    if type(value) not in (int, float):
        raise ValueError("Expected numeric clip seconds")
    try:
        seconds = float(value)
    except OverflowError:
        raise ValueError("Invalid clip seconds") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid clip seconds")
    return seconds


def _valid_id(value):
    return isinstance(value, str) and bool(value) and value == value.strip()


def _references(anchors):
    if not isinstance(anchors, dict) or not set(anchors) <= set(_LISTS + _SINGLES):
        raise ValueError("anchors: invalid fields")
    refs = {}
    for name in _LISTS:
        ids = anchors.get(name)
        if not isinstance(ids, list) or not ids or not all(map(_valid_id, ids)):
            raise ValueError(f"anchors.{name}: expected a non-empty list of IDs")
        if len(set(ids)) != len(ids):
            raise ValueError(f"anchors.{name}: repeated ID")
        refs[name] = ids
    for name in _SINGLES:
        key = anchors.get(name)
        if key is not None:
            if not _valid_id(key):
                raise ValueError(f"anchors.{name}: expected a single ID or null")
            refs[name] = [key]
    return refs


def key_ids(anchors) -> set[str]:
    """Only these events require an evidence_ready timestamp."""
    refs = _references(anchors)
    return {key for name in _READY for key in refs.get(name, ())}


def _resolve(scene, evidence, anchors):
    if scene not in ("S1", "S2", "S3", "S4"):
        raise ValueError("scene: unknown group")
    refs = _references(anchors)
    if scene == "S1":
        if "join_after" not in refs:
            raise ValueError("anchors.join_after: required for history gap")
    else:
        if "join_after" in refs:
            raise ValueError("anchors.join_after: only valid for history gap")
        for name in ("trigger", "available"):
            if name not in refs:
                raise ValueError(f"anchors.{name}: required for inspection")
    if scene == "S4" and len(refs["context"]) < 2:
        raise ValueError("anchors.context: two distinct signals required")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("evidence: missing events")
    index = {}
    for event in evidence:
        if not isinstance(event, dict):
            raise ValueError("evidence: invalid event")
        key = event.get("id")
        if not _valid_id(key) or key in index:
            raise ValueError("evidence.id: invalid or duplicate ID")
        index[key] = event
    unknown = [name for name, ids in refs.items() if any(i not in index for i in ids)]
    if unknown:
        raise ValueError("anchors: unknown evidence ID in " + ", ".join(unknown))
    return {name: [index[k] for k in ids] for name, ids in refs.items()}


def validate_anchors(scene, evidence, anchors) -> None:
    """Check structure and referential integrity before localizing any key times."""
    _resolve(scene, evidence, anchors)


def timeline(scene, evidence, anchors, duration):
    """Return join, cut, trigger and available in seconds or reject a bad window.

    The first two times delimit [join, cut). The caller still checks the *content*
    of the isolated prefix, including whether two S4 observations truly conflict.
    """
    duration = _seconds(duration)
    if duration <= 0:
        raise ValueError("Empty clip")
    resolved = _resolve(scene, evidence, anchors)
    for event in evidence:
        if event.get("modality") not in ("video", "audio", "speech"):
            raise ValueError("Unknown evidence modality")
        start, end = (_seconds(event.get(k)) for k in ("start", "end"))
        if not start <= end <= duration:
            raise ValueError("Evidence outside its measured interval")
    for name in _READY:
        for event in resolved.get(name, ()):
            try:
                ready = _seconds(event.get("evidence_ready"))
            except ValueError:
                raise ValueError(f"anchors.{name}: missing or invalid evidence_ready") from None
            if not event["start"] <= ready <= event["end"]:
                raise ValueError(f"anchors.{name}: evidence_ready outside its measured interval")
    context, truth = resolved["context"], resolved["truth"]
    single = {name: resolved[name][0] for name in _SINGLES if name in resolved}
    speech = sorted((e["start"], e["end"]) for e in evidence if e["modality"] == "speech")

    def next_tick(t):
        # Never round a sub-millisecond evidence time down into the decision input.
        return math.ceil((Decimal(str(t)) + Decimal(str(STEP_SECONDS))) * 1000) / 1000

    def after(boundary):
        # Move strictly past the evidence boundary, including overlapping speakers.
        t = next_tick(boundary)
        for start, end in speech:
            if start < t < end:
                t = next_tick(end)
        return t

    if scene == "S1":
        merged = single["join_after"]["end"]
        if any(e["end"] > merged for e in truth):
            raise ValueError("Unfinished history at join anchor")
        join = after(merged)
    else:
        join = 0.0

    trigger = single["trigger"]["start"] if "trigger" in single else None
    available = single["available"]["evidence_ready"] if "available" in single else None
    if trigger is not None and available is not None and trigger >= available:
        raise ValueError("Result precedes inspection")
    if scene != "S1" and any(not trigger < e["evidence_ready"] <= available for e in truth):
        raise ValueError("Truth outside inspection window")

    if any(e["evidence_ready"] < join for e in context):
        raise ValueError("Required context hidden at join")
    # Prefer a completed context action. An ongoing visual observation may
    # already be usable before it ends, except for S3's prerequisite operation.
    bounds = [duration]
    for name in ("trigger", "first_leak", "deadline"):
        if name in single:
            bounds.append(single[name]["start"])
    if available is not None:
        bounds.append(available)
    latest = float(Decimal(str(min(bounds))) - Decimal(str(REACTION_SECONDS)))
    ready = max(e["evidence_ready"] for e in context)
    complete = max(e["end"] for e in context)
    cut = after(complete)
    if cut > latest and scene != "S3":
        cut = after(ready)
    if not join < cut <= latest or cut <= ready:
        raise ValueError("No leak-free decision window with sufficient reaction time")
    return dict(join=join, cut=cut, trigger=trigger, available=available)
