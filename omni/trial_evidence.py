"""One canonical event table. Never let annotations, time repairs or IDs alter the task."""
import math

from . import pilot
from .trial_language import ANCHORS, task_prompt
from .trial_clock import ANCHOR_INSTRUCTION, key_ids, validate_anchors


EXTRACT = """独立听、看当前完整第一人称片段。原始事件索引只作定位，绝不能当成原片对白或事实。
依次记录操作、状态变化、语音原话、环境声、遮挡、请求、检查动作与结果。口头报告与核验事实要分开。
有依据时才关联声源与操作，不能从录音缺失推断操作失败。不要出题、标注是否追问或自己编号。
如果声画确认某条原始事件且粒度、边界相同，填 match=exact 和 source_event 中的原索引编号，
程序会使用原始起止时间。索引中 clipped=true 表示仅截到事件的一部分，严禁标为 exact。
此时只记录片内独立可证实的细节，使用 match=detail，不能将窗口边界当作动作开始或结束。
片内时间或事实无法确认时只写入 uncertainties。细分动作、新证据或原标注有偏差时用 match=detail 或 extra，
给出独立观测到的窗口内起止秒数，无法可靠关联时 source_event=null。对冲突单列，不能凭空猜时间。
每条只描述直接事实，不在 fact 里写编号。不填写 evidence_ready。
返回 {"evidence":[{"source_event":"原事件编号或null","match":"exact/detail/extra",
"start":片内起秒或null,"end":片内止秒或null,"modality":"video/speech/audio","fact":"所见、原话或所闻"}],
"uncertainties":[],"source_disagreements":[]}。"""

# Retained for tools/build_annotation_guide.py.
CONSTRUCT = task_prompt("zh")

EXTRACT_EN = """Observe the entire first-person clip. Treat the source index only as a locator.
Log actions, state changes, verbatim speech, environmental sounds, occlusions, requests,
checks and their observable results in order. Separate a spoken claim from its verification.
Link a sound to an action only when supported. Do not invent unheard words or infer failure
from missing audio. Do not create a task, choose an action, assign IDs or set evidence_ready.
Use match=exact and the original source_event ID only for a fully confirmed event with the
same boundaries and granularity. A clipped index can never be exact. Use detail for a finer
observation or uncertain source boundaries, extra for new evidence, and null for unknown
source_event. Provide observed clip-relative start/end seconds for detail and extra.
Put unconfirmed observations or uncertain times in uncertainties, discrepancies in
source_disagreements. Return one object with this structure:
{"evidence":[{"source_event":null,"match":"extra","start":0.0,"end":1.0,
"modality":"video/speech/audio","fact":"direct fact without IDs"}],
"uncertainties":[],"source_disagreements":[]}"""

SUPPORT = """独立核查原片能否支持一次真实的用户补充。你只收到需要报告的客观变量、取证方式和原始证据子集。
仅凭这些证据，能否对指定对象、时段、属性和必要单位给出一个唯一明确的取值？按字面理解，不能靠猜。
计数须有完整统计范围，未看到的动作不算不存在。不要把展示或检查的动作当成结果，也不要用修正后推断修正前。
先尝试找一个与证据相容但取值不同的反例。有歧义、缺少参照或需要另一项事实时，返回 {"insufficient":true,"reason":"缺什么"}。
否则只返回 {"value":"能报告的最小原始值","one_fact":true,"unambiguous":true,
"citations":[{"id":"EV_编号","quote":"从该条 fact 原文逐字连续摘录的支持片段"}],"unresolved_risks":[]}。
每条用于证明的事实各引一次，不引用未给出的事实，不作任务判断。"""


SUPPORT_EN = """Verify the requested fact using only the supplied evidence subset. Can a single
value be established for the correct object, time, attribute and units? Look for a different
value compatible with that evidence. Missing observations are not proof of absence. Counts
require full coverage. A test needs a result, and repairs may change the state. If ambiguous
return {"insufficient":true,"reason":"what is missing"}. Otherwise return
{"value":"minimal report","one_fact":true,"unambiguous":true,
"citations":[{"id":"EV_ID","quote":"contiguous exact excerpt from this fact"}],"unresolved_risks":[]}.
Cite each supporting fact once. Do not decide the original task."""


def check_support(call, gap, ev, anchors, *, language="zh"):
    """This private witness is never sent to a question writer, solver or blind reviewer."""
    truth = [e for e in public_table(ev) if e["id"] in anchors["truth"]]
    facts = {e["id"]:e["fact"] for e in truth}
    if not facts or set(facts) != set(anchors["truth"]):
        raise ValueError("无法定位完整的取值依据。")
    out = call("critic", "support_check", SUPPORT_EN if language == "en" else SUPPORT,
               dict(slot=gap["slot"],method=gap["method"],evidence=truth))
    if out.get("insufficient") or out.get("one_fact") is not True or out.get("unambiguous") is not True \
            or out.get("unresolved_risks") != [] or not pilot.nonempty(out.get("value")):
        raise ValueError("原片证据未能独立确定一个可报告的取值。")
    citations = out.get("citations")
    if (not isinstance(citations,list) or not citations
            or not all(isinstance(c,dict) and pilot.nonempty(c.get("id")) and c["id"] in facts
                       and pilot.nonempty(c.get("quote")) and c["quote"] in facts[c["id"]] for c in citations)
            or len({c["id"] for c in citations})!=len(citations)):
        raise ValueError("原片取值依据缺少可逐字核验的引用。")
    return [c["id"] for c in citations]

REPAIR = """仅重选标记为无效的引用。任务、事实、已有合法引用、语义、时间全部冻结。
只从所给 evidence 的 EV_ 编号选择，返回 {"anchors":{...}}。每个待补位置用一条证据替换，不能删去约束。
找不到对应事件，返回 {"insufficient":true}。""" + ANCHOR_INSTRUCTION

LOCATE = """仅核实指定事件。按本次短片开头为 0 秒，逐项指出最早从该声画片段能确认给定事实的时刻。
每个时刻须落在给定的 [start,end] 区间内，不得修改事件、猜测、用最近边界替代或引用未列出的事件。
若不能确认，返回 {"insufficient":true}。否则只返回 {"ready":{"EV_编号":片段内数值秒}}。"""


REPAIR_EN = """Replace only the invalid references marked ?. Keep all facts, the task, valid IDs,
meaning and timing fixed. Use one supplied EV_ ID per missing reference. Preserve all constraints.
Return {"anchors":{...}} or {"insufficient":true} if unsupported.
""" + ANCHORS["en"]

LOCATE_EN = """Using the start of this clip as zero, identify the earliest time each listed fact
is established by this recording. Every time must lie in the supplied [start,end] interval.
Do not modify events, guess, clamp times or add other events. Return {"insufficient":true}
if unconfirmed. Otherwise return {"ready":{"EV_ID":0.0}} with numeric seconds for each ID."""


def _number(x):
    return type(x) in (int, float) and 0 <= x <= 1e6 and math.isfinite(x)


def _interval(e, duration):
    a, b = e.get("start"), e.get("end")
    return _number(a) and _number(b) and a <= b <= duration


def normalize(raw, index, duration, *, quarantine=None):
    """Keep original row numbers. Passing an audit list isolates clipped exact matches.

    Default strict mode still rejects them for historical replays that zip input
    observations with normalized rows. An isolated row cannot supply an anchor.
    """
    sources = {e["id"]: e for e in index}
    observations = raw.get("evidence")
    if not isinstance(observations, list) or not observations:
        raise ValueError("缺少可核实的声画证据。")
    result = []
    for n, obs in enumerate(observations, 1):
        if (not isinstance(obs, dict) or not pilot.nonempty(obs.get("fact"))
                or obs.get("modality") not in ("video", "audio", "speech")):
            raise ValueError("观察事实或模态无效。")
        ref = obs.get("source_event")
        src = sources.get(ref) if isinstance(ref, str) else None
        match = obs.get("match")
        uid = f"EV_{n:03d}"
        if match == "exact":
            if not src or not _interval(src, duration):
                raise ValueError("完整原标注未找到或边界已经截断。")
            if _interval(obs, duration) and (
                obs["end"] < src["start"] or obs["start"] > src["end"]
            ):
                raise ValueError("声画与原事件时间完全不相交。")
            if src.get("clipped"):
                if quarantine is None or src["clipped"] is not True:
                    raise ValueError("完整原标注未找到或边界已经截断。")
                record = dict(step="quarantine_clipped_exact", accepted=False,
                              observation_id=uid, source_event=ref, modality=obs["modality"],
                              issue="跨窗原标注被误报为完整匹配，此条证据已隔离。")
                if obs["modality"] == "speech":
                    # The union can veto a cut, never establish a positive boundary.
                    spans = [src, obs] if _interval(obs, duration) else [src]
                    record["speech_guard_clip_s"] = [min(e["start"] for e in spans),
                                                     max(e["end"] for e in spans)]
                quarantine.append(record)
                continue
            clock, origin = src, "source"
        elif match in ("detail", "extra", None) and _interval(obs, duration):
            clock, origin = obs, "observation"
        else:
            raise ValueError("缺少可靠的原标注或声画起止时间。")
        result.append(dict(id=uid, start=clock["start"], end=clock["end"],
                           modality=obs["modality"], fact=obs["fact"],
                           source_event_ids=[ref] if src else [], time_source=origin))
    if not result:
        raise ValueError("隔离跨窗误报后无可核实的声画证据。")
    return result


def guard_quarantine(ts, operations):
    """Reject join or cut within isolated speech. All times are clip-relative."""
    for entry in operations:
        if entry.get("step") != "quarantine_clipped_exact" or entry.get("modality") != "speech":
            continue
        start, end = entry["speech_guard_clip_s"]
        if any(start < ts[k] < end for k in ("join", "cut")):
            raise ValueError("接入或决策时刻可能截断已隔离的跨窗语音。")


def public_table(ev):
    """Only these keys can reach the constructor. No mining proposals or raw source IDs."""
    return [{k: e[k] for k in ("id", "start", "end", "modality", "fact")} for e in ev]


def anchor_shape(anchors):
    """Only normalize one-to-one container differences, never choose among alternatives."""
    if not isinstance(anchors, dict):
        raise ValueError("锚点不是对象。")
    result = dict(anchors)
    for name in ("context", "truth"):
        v = anchors.get(name)
        if isinstance(v, str) and v:
            result[name] = [v]
    for name in ("trigger", "join_after", "available", "deadline", "first_leak"):
        v = anchors.get(name)
        if isinstance(v, list):
            if len(v) != 1 or not isinstance(v[0], str):
                raise ValueError("单值锚点的引用数量无效。")
            result[name] = v[0]
    return result


def resolve_anchors(scene, ev, gap, call, log, *, language="zh"):
    anchors = anchor_shape(gap.get("anchors"))
    if anchors != gap.get("anchors"):
        log.append(dict(step="normalize_container", accepted=True))
    try:
        validate_anchors(scene, ev, anchors)
        return anchors
    except ValueError as exc:
        issue = str(exc)
    legal = {e["id"] for e in ev}
    def redact(x):
        return x if isinstance(x, str) and x in legal else "?"
    frozen = {}
    required = {"join_after"} if scene == "S1" else {"trigger","available"}
    for k in ("context","truth","join_after","trigger","available","deadline","first_leak"):
        v = anchors.get(k)
        if k in ("context", "truth"):
            if v is None:
                v = []
            if not isinstance(v, list):
                raise ValueError(issue)
            frozen[k] = [redact(x) for x in v]
            minimum = 2 if k == "context" and scene == "S4" else 1
            frozen[k].extend(["?"] * max(0, minimum-len(v)))
        else:
            frozen[k] = None if v is None and k not in required else redact(v)
    if not any("?" in v for v in frozen.values() if v is not None):
        raise ValueError(issue)
    entry = dict(step="anchor_repair", issue=issue, accepted=False)
    log.append(entry)
    reply = call("constructor", "anchor_repair", REPAIR_EN if language == "en" else REPAIR,
                 dict(scene=scene, goal=gap["goal"], slot=gap["slot"], method=gap["method"],
                      evidence=public_table(ev), frozen=frozen))
    fixed = reply.get("anchors")
    if reply.get("insufficient") or not isinstance(fixed, dict):
        raise ValueError("没有能支持原任务的有效事件引用。")
    validate_anchors(scene, ev, fixed)
    if set(fixed) != set(frozen):
        raise ValueError("引用修复改变了字段。")
    for k, value in frozen.items():
        if isinstance(value, list):
            if (len(fixed[k]) != len(value)
                    or any(a != "?" and a != b for a, b in zip(value, fixed[k]))):
                raise ValueError("引用修复改变了合法的事件或数量。")
        elif (value == "?" and fixed[k] is None) or (value != "?" and value != fixed[k]):
            raise ValueError("引用修复改变了原约束。")
    entry["accepted"] = True
    return fixed


def localize(ev, anchors, gap, call, full, ff, duration, log, *, language="zh"):
    """For keys only, use explicit completion boundaries or time a cropped set of events."""
    required = key_ids(anchors)
    at_end = gap.get("ready_at_end", [])
    if not isinstance(at_end, list) or not all(isinstance(x, str) for x in at_end):
        at_end = []
    completion = required.intersection(at_end)
    pending = []
    for e in ev:
        if e["id"] in completion:
            e.update(evidence_ready=e["end"], ready_source="completion")
        elif e["id"] in required:
            pending.append(e)
    for step in ("locate", "locate_repair"):
        if not pending:
            return
        # Re-encode so the model never sees the user's task or any out-of-window footage.
        start = max(0, math.floor((min(e["start"] for e in pending)-.35)*1000)/1000)
        end = min(duration, math.ceil((max(e["end"] for e in pending)+.35)*1000)/1000)
        short = full.with_name(full.stem + "-" + step + ".mp4")
        pilot.cutmedia(ff, full, start, end, short)
        targets = [dict(e, start=round(e["start"]-start, 6), end=round(e["end"]-start, 6))
                   for e in public_table(pending)]
        entry = dict(step=step, offset=start, end=end, target_ids=[x["id"] for x in targets])
        log.append(entry)
        reply = call("extractor", step, LOCATE_EN if language == "en" else LOCATE, {"events":targets}, short)
        if reply.get("insufficient"):
            raise ValueError("声画无法确认关键事实，禁止猜测可知时刻。")
        ready = reply.get("ready")
        failed = []
        for e in pending:
            t = ready.get(e["id"]) if isinstance(ready, dict) else None
            absolute = round(start + t, 6) if _number(t) else None
            if absolute is None or not e["start"] <= absolute <= e["end"]:
                failed.append(e)
            else:
                e.update(evidence_ready=absolute, ready_source=step)
        pending = failed
        entry["unresolved"] = [e["id"] for e in pending]
    if pending:
        raise ValueError("局部定位仍缺失或超出关键事件范围。")
