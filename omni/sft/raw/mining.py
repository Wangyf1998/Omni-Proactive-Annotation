"""High-recall source-event rules. A proposal is not a gold ASK label."""

import hashlib
import re
from bisect import bisect_left
from collections import defaultdict, deque
from dataclasses import dataclass

from ..schema import Candidate
from .sources import Source

CHANGE = re.compile(
    r"\b(?:add|pour|put|drop|insert|load|install|screw|connect|coat|spray|place|spread|attach|mix|transfer|remove|withdraw|pick up|slide|weigh)\b",
    re.I,
)
CLOSE = re.compile(r"\b(?:close|cover|mix|stir|shake|seal|shut|fold|blend|turn over|hide)\b", re.I)
READ = re.compile(
    r"\b(?:show me|let me see|read (?:out|me|the)|what (?:do |can |did |does |are )?(?:you|it|the)|what.s on|can you see|tell me what|tilt|turn it (?:over|around)|which (?:page|screen))\b",
    re.I,
)
VIEW = re.compile(
    r"\b(?:screen|display|menu|label|page|number|symbol|icon|read|says?|see|show|indicator|light|writing|marking|colour|color|serial|level|inside)\b",
    re.I,
)
REVEAL = re.compile(
    r"\b(?:show|turn|rotate|read|reveal|inspect|open|expose|uncover|display|flip)\b", re.I
)
READBACK = re.compile(
    # HoloAssist readbacks often omit the noun, e.g. 'Still says "please, wait".'
    r"(?:\b(?:screen|display|menu|label|indicator|monitor|meter|gauge|scale|panel)"
    r"\s+(?:now\s+)?(?:reads|says|shows|displays|is showing)"
    r"|\bit\s+(?:still\s+)?(?:says|reads)|^\s*still\s+(?:says|reads))"
    r"(?:\s+here)?[\s,:\"“']+\w+"
    r"|\b(?:start menu|home screen|error message)\s+(?:came up|appeared|popped up)\b",
    re.I,
)
TEST = re.compile(
    r"\b(?:test|measure|weigh|thermometer|check (?:if|whether|the temperature|the weight|the consistency)|listen|feel|taste|probe|tug|try (?:it|turning)|press|push (?:the )?button|squeeze|validate)\b",
    re.I,
)
# An actuation alone gives no diagnostic result. Look for a nearby device response.
ACTUATE = re.compile(
    r"\b(?:toggle|activate|switch on|power on|turn on|start|ring|push|pull)\b"
    r".*\b(?:button|switch|lever|motor|engine|doorbell|bell|buzzer|alarm|timer|machine|blender|mixer)\b",
    re.I,
)
RESPONSE = re.compile(
    r"\b(?:(?:beep|buzz|whirr?|ring|hum|hiss|click|ding)(?:s|es|ed|ing)?|humm(?:ed|ing)|"
    r"(?:chim|rattl|whistl)(?:es?|ed|ing)|(?:alarm|bell|buzzer)s?|rang)\b",
    re.I,
)
FIX = re.compile(
    r"\b(?:reinstall|repair|replace|reconnect|adjust|tighten|reinsert|fix|correct it|change it)\b",
    re.I,
)
RECHECK = re.compile(
    r"\b(?:check|again|verify|confirm|inspect|read|look|compare|measure|show|double.check|test|examine|turn over|rotate)\b",
    re.I,
)
CONTRAST = re.compile(
    r"\b(?:no|not|isn.t|wasn.t|wrong|actually|disagree|opposite|backwards|other way|don.t think|reverse[ds]?|upside down|instead|incorrect)\b",
    re.I,
)
OPPOSITE = (
    {"left", "right"},
    {"on", "off"},
    {"up", "down"},
    {"front", "back"},
    {"open", "closed"},
    {"in", "out"},
    {"clockwise", "counterclockwise"},
    {"top", "bottom"},
    {"yes", "no"},
)
COUNT = set("one two three four five six seven eight nine ten".split())
REVERSES = {
    "insert": {"remove", "withdraw", "eject"},
    "withdraw": {"insert", "load"},
    "remove": {"insert", "attach", "install"},
    "install": {"remove", "disassemble"},
    "attach": {"detach", "remove"},
    "screw": {"unscrew"},
    "load": {"unload", "withdraw"},
}
STOP = set(
    "this that over here there where what right left should going want just need okay have your yeah like look think about with from into will other more move thing turn know please take".split()
)
FOCUS = {
    "S1": "Follow the same object across the recording. Separate attempted and completed state changes. Check what remains visible or audible after the transition.",
    "S2": "Distinguish the camera view from the operator's view. Identify when the relevant attribute can first be read or heard. Separate requests, acknowledgments and actual readbacks.",
    "S3": "Localize the preparation, the physical test and the result separately. Listen for non-speech sounds. Note any intervening repair, substitution or change of state.",
    "S4": "Track the same object and property. Attribute each statement and compare competing observations with independent evidence. Note changes of state between observations.",
}
TASK = {
    "S1": "Use a task that depends on pre-join history of the same object. Reject if prefix already reveals it, the user could not recall it, or the later operation undid it. Reconstruct only the missing fact.",
    "S2": "Request a view or a factual readback unavailable at first. The supplement must actually reveal the requested attribute, not just acknowledge an instruction.",
    "S3": "Ask for one physical check. Require an observable result in the supplement. Reject routine actions without a diagnostic result and tests preceded by a state-changing repair.",
    "S4": "Require two conflicting claims about the same object, attribute and reference state in the prefix. Both must be available by the query anchor. An error label alone never suffices. Require independent disambiguation.",
}


def context_rows(rows, anchors, cut, limit):
    """Keep anchors and nearby context even in dense, mixed-source event tables."""
    if len(rows) <= limit:
        return rows
    keep = set(anchors)
    times = [cut] + [row["start_s"] for row in rows if row["id"] in keep]

    def distance(row):
        return min(max(row["start_s"] - t, t - row["end_s"], 0) for t in times)

    ordered = sorted(rows, key=distance)
    # Keep the nearest contextual cue of each available kind before filling by proximity.
    # This bounds the prompt without demoting all sound rows or losing a late readback.
    seen = set()
    for row in ordered:
        if row["id"] in keep:
            continue
        kind = "speech" if "words" in row else "sound" if row.get("verb") == "sound" else "action"
        if kind not in seen and len(keep) < limit:
            keep.add(row["id"])
            seen.add(kind)
    chosen = sorted(ordered, key=lambda row: row["id"] not in keep)[:limit]
    return sorted(chosen, key=lambda row: row["start_s"])


@dataclass
class Proposal:
    case: Candidate
    source: Source | None
    rule: str
    score: int
    anchors: list

    def info(self):
        c = self.case
        return {
            "id": c.id,
            "dataset": c.dataset,
            "video_id": c.video_id,
            "scene": c.scene,
            "mode": c.mode,
            "rule": self.rule,
            "score": self.score,
            "anchor_ids": self.anchors,
            "source_available": bool(self.source),
            "ranges_s": {k: v.range_s for k, v in c.files.items()},
        }

    def brief(self):
        c = self.case
        rows = context_rows(c.events, self.anchors, c.files["prefix"].range_s[1], 14)
        return {**self.info(), "events": rows}


def contradictory(a, b):
    if a.speaker == b.speaker and not CONTRAST.search(b.text):
        return False
    x, y = [set(re.findall(r"\b[a-z]+\b|\d+", e.text.lower())) for e in (a, b)]
    common = {k for k in x & y if len(k) > 3} - STOP
    if any(x & p and y & p and not x & y & p for p in OPPOSITE):
        return True
    counts = [{k for k in v if k in COUNT or k.isdigit()} for v in (x, y)]
    return bool(
        common
        and ((all(counts) and counts[0] != counts[1]) or CONTRAST.search(b.text))
        or (CONTRAST.search(a.text) and CONTRAST.search(b.text))
    )


def proposals(rec, source, per_video=2):
    start = source.offset if source else 0
    stop = source.end if source and source.end else rec.duration
    original = rec.events
    if not original:
        return []
    stop = stop or max(e.end for e in original)
    rows = [e for e in original if e.start < stop and e.end > start]
    act = [e for e in rows if e.kind == "action"]
    talk = [e for e in rows if e.kind == "speech"]
    responses = [
        e
        for e in rows
        if (
            e.kind == "sound"
            or (e.kind == "speech" and e.speaker == "operator" and "?" not in e.text)
        )
        and RESPONSE.search(e.text.replace("_", " "))
    ]
    found = defaultdict(list)

    def add(scene, mode, rule, score, pre, extra, anchors):
        p, q = round(max(start, pre[0]), 3), round(min(stop, pre[1]), 3)
        x, y = round(max(start, extra[0]), 3), round(min(stop, extra[1]), 3)
        if mode == "replay" and extra[1] <= start and source:
            part = next(
                (
                    s
                    for s in source.earlier
                    if s.offset <= anchors[0].start and anchors[0].end <= s.end
                ),
                None,
            )
            if not part:
                return
            x, y = round(max(part.offset, extra[0]), 3), round(min(part.end, extra[1]), 3)
        if q - p < 2 or y - x < 0.35 or y - x > 48:
            return
        early = mode in ("continuous", "replay")
        if (early and y > p) or (not early and q > x):
            return
        if mode == "continuous" and q - x > 58:
            return
        if not early and y - p > 64:
            return
        if any(e.start < start or e.end > stop for e in anchors[-1:]):
            return
        ranges = {"prefix": [p, q], "supplement": [x, y]}
        if mode == "continuous":
            ranges["full"] = [x, q]
        # Non-contiguous older footage is a separate upload for replay.
        lo = p if mode == "replay" else min(p, x)
        hi = q if early else y
        ranges["context"] = [round(max(start, lo - 0.6), 3), round(min(stop, hi + 0.8), 3)]
        found[scene].append((score, rule, mode, ranges, [e.id for e in anchors]))

    for i, e in enumerate(act):
        if e.start < start or e.end > stop:
            continue
        if CHANGE.search(e.text) and e.end - e.start < 36:
            tail = [a for a in act[i + 1 : i + 22] if 0 <= a.start - e.end <= 24 and a.end <= stop]
            closes = [
                a
                for a in tail
                if (CLOSE.match(a.text) if rec.dataset == "holoassist" else CLOSE.search(a.text))
                and a.end - e.end <= 12
            ]
            join = max(e.end + 0.45, closes[0].end + 0.12 if closes else e.end + 0.8)
            downstream = next(
                (a for a in tail if a.start >= join + 2 and a.start - join < 15), None
            )
            undo = REVERSES.get(e.text.split()[0].lower(), set())
            if downstream and not any(
                a.start < downstream.start
                and a.text.split()[0].lower() in undo
                and a.text.split()[-1].lower() == e.text.split()[-1].lower()
                for a in tail
            ):
                marks = [e] + closes[:1] + [downstream]
                score = (
                    4
                    + 3 * bool(closes)
                    + int(
                        bool(
                            re.search(r"\b(add|pour|insert|load|coat|install|drop)\b", e.text, re.I)
                        )
                    )
                )
                add(
                    "S1",
                    "continuous",
                    "prior_change_then_later_action",
                    score,
                    (join, downstream.start - 0.05),
                    (e.start - 0.25, e.end + 0.15),
                    marks,
                )
        if REVEAL.search(e.text) and VIEW.search(e.text):
            add(
                "S2",
                "report",
                "attribute_reveal",
                5,
                (e.start - 9, e.start - 0.3),
                (e.start - 0.15, e.end + 1.5),
                [e],
            )
        test = TEST.search(e.text)
        if test or ACTUATE.search(e.text):
            trigger = next(
                (
                    s
                    for s in reversed(talk)
                    if s.end <= e.start and e.start - s.end <= 6 and TEST.search(s.text)
                ),
                None,
            )
            onset = trigger.start if trigger else e.start
            if any(FIX.search(a.text) for a in act[max(0, i - 8) : i] if onset < a.start < e.start):
                continue
            diagnostic = bool(
                re.search(r"temperat|test|measur|weigh|check|thermometer|feel|listen", e.text, re.I)
            )
            boundary = min(
                [stop]
                + [
                    max(e.end, a.start - 0.05)
                    for a in act[i + 1 : i + 10]
                    if a.start >= e.end
                    and (TEST.search(a.text) or ACTUATE.search(a.text) or FIX.search(a.text))
                ]
            )
            # An event label only locates a possible result. The evidence agent still
            # has to verify its source, timing and diagnostic value on the real clip.
            lo = bisect_left(responses, e.start, key=lambda row: row.start)
            response = next(
                (
                    r
                    for r in responses[lo : lo + 6]
                    if r.start <= e.end + 2.2 and r.end <= min(boundary, e.end + 8)
                ),
                None,
            )
            if not response and not (
                test and (diagnostic or trigger or re.search(r"button|switch|lever", e.text, re.I))
            ):
                continue
            end = min(boundary, max(e.end + 2.2, response.end + 0.3 if response else 0))
            add(
                "S3",
                "test",
                "check_with_response" if response else "physical_check",
                5 + 2 * diagnostic + 2 * bool(trigger) + int(bool(response)),
                (onset - 10, onset - 0.3),
                (max(e.start - 0.20, trigger.end if trigger else 0), end),
                ([trigger] if trigger else []) + [e] + ([response] if response else []),
            )
    for i, e in enumerate(talk):
        # An operator can volunteer a reading without an instructor first asking.
        if (
            e.speaker == "operator"
            and READBACK.search(e.text)
            and "?" not in e.text
            and not any(
                0 <= e.start - s.end <= 9 and READ.search(s.text) and VIEW.search(s.text)
                for s in talk[max(0, i - 4) : i]
            )
        ):
            add(
                "S2",
                "report",
                "operator_readback",
                7,
                (e.start - 10, e.start - 0.3),
                (e.start - 0.10, e.end + 0.22),
                [e],
            )
        if READ.search(e.text) and VIEW.search(e.text):
            for reply in talk[i + 1 : i + 5]:
                if reply.start - e.end > 9:
                    break
                if reply.start < e.end or reply.speaker == e.speaker:
                    continue
                if re.fullmatch(
                    r"(yeah|yes|right|no|ok(ay)?|uh|sure|hmm)[.?!, ]*", reply.text.strip(), re.I
                ):
                    continue
                add(
                    "S2",
                    "report",
                    "request_then_readback",
                    9,
                    (e.start - 10, e.start - 0.22),
                    (max(e.end + 0.008, reply.start - 0.12), reply.end + 0.22),
                    [e, reply],
                )
                break
        for prev in reversed(talk[max(0, i - 4) : i]):
            if e.start - prev.end > 12:
                break
            if not contradictory(prev, e):
                continue
            verify = next(
                (
                    a
                    for a in rows
                    if a.start >= e.end + 0.4
                    and a.start - e.end <= 15
                    and a.kind != "sound"
                    and RECHECK.search(a.text)
                ),
                None,
            )
            if verify:
                outcome = next(
                    (s for s in talk[i + 1 :] if verify.end <= s.start < verify.end + 5), None
                )
                if not any(FIX.search(a.text) for a in act if e.end <= a.start < verify.start):
                    add(
                        "S4",
                        "recheck",
                        "conflict_then_recheck",
                        9,
                        (prev.start - 4, e.end + 0.15),
                        (verify.start - 0.10, (outcome or verify).end + 1.2),
                        [prev, e, verify] + ([outcome] if outcome else []),
                    )
            # Replay is a review-only fallback. It must involve an identifiable earlier view.
            near = [
                a
                for a in act
                if a.end >= prev.start - 3 and a.start < e.end and len(a.text.split()) >= 2
            ]
            if near:
                obj = near[-1].text.split()[-1].lower()
                past = max(
                    (
                        a
                        for a in reversed(original)
                        if a.kind == "action"
                        and 5 < prev.start - a.end < 180
                        and obj in a.text.lower().split()
                        and (
                            a.start >= start
                            or (
                                source
                                and any(
                                    s.offset <= a.start and a.end <= s.end for s in source.earlier
                                )
                            )
                        )
                        and re.search(
                            r"open|remove|withdraw|disassemble|inspect|show|lift", a.text, re.I
                        )
                    ),
                    key=lambda a: (
                        bool(re.match(r"open|remove|withdraw|disassemble", a.text, re.I)),
                        a.end,
                    ),
                    default=None,
                )
                if past:
                    add(
                        "S4",
                        "replay",
                        "conflict_with_earlier_view",
                        6,
                        (prev.start - 3, e.end + 0.2),
                        (past.start - 0.4, past.end + 0.4),
                        [past, prev, e],
                    )
            break

    result = []
    for scene, options in found.items():
        selected = []
        for score, rule, mode, ranges, ids in sorted(
            options, key=lambda o: (-o[0], o[3]["prefix"][1])
        ):
            cut = ranges["prefix"][1]
            if any(abs(cut - prior) < 8 for prior in selected):
                continue
            relevant = [
                e
                for e in (original if mode == "replay" else rows)
                if any(
                    e.start < b and e.end > a for a, b in (ranges["context"], ranges["supplement"])
                )
            ]
            ev = context_rows([e.data() for e in relevant], ids, cut, 60)
            key = hashlib.sha256(
                repr((rec.dataset, rec.video, scene, mode, ranges, ids)).encode()
            ).hexdigest()[:18]
            uid = f"{rec.dataset}-{scene}-{key}"
            files = {k: {"file": f"media/{uid}/{k}.mp4", "range_s": v} for k, v in ranges.items()}
            case = Candidate(
                id=uid,
                dataset=rec.dataset,
                scene=scene,
                video_id=rec.video,
                mode=mode,
                focus=FOCUS[scene],
                task_constraint=TASK[scene],
                files=files,
                events=ev,
                review=mode == "replay",
            )
            result.append(Proposal(case, source, rule, score, ids))
            selected.append(cut)
            if len(selected) >= per_video:
                break
    return result


def balanced(items):
    pools = defaultdict(lambda: defaultdict(deque))
    for p in sorted(items, key=lambda p: (-p.score, p.case.id)):
        pools[p.case.scene][p.case.dataset].append(p)
    order = {s: deque(sorted(v, key=lambda d: (-v[d][0].score, d))) for s, v in pools.items()}
    while pools:
        for scene in sorted(pools):
            dataset = order[scene].popleft()
            group = pools[scene][dataset]
            yield group.popleft()
            if group:
                order[scene].append(dataset)
            if not order[scene]:
                del pools[scene]
