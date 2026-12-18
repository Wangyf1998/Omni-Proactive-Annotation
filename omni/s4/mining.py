"""Find potentially decisive checks in raw recordings, before authoring any conflict."""

import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from ..sft.raw.sources import DATASETS, Corpus

# An index hit only reserves AV for inspection. Neither a step description nor an
# error flag is proof of an action, a competing claim, or the outcome of a test.
_CHECKS = [
    ("recount", 7, r"count|recount|tally|counting|re-count|count again"),
    ("measurement", 7, r"weigh|measure|measuring|thermometer|read(?:ing)?|weighing"),
    ("inspection", 6, r"recheck|re-check|verify|check|inspect|compare|confirm|double.check"),
    ("reveal", 5, r"show|display|reveal|expose|uncover|turn over|flip over|look at"),
    ("physical_test", 5, r"test|probe|tug|try turning|listen|feel|squeeze"),
    ("actuation", 3, r"press|toggle|push|activate|switch on|power on|turn on|start|pull"),
    ("exposure", 3, r"remove|open|disassemble|take off"),
]
_CHECKS = [
    (name, weight, re.compile(r"\b(?:" + expr + r")\b", re.I)) for name, weight, expr in _CHECKS
]
_FIX = re.compile(
    r"\b(?:adjust|repair|fix|replace|correct|reinstall|reconnect|reinsert|tighten|refill|redo)\b",
    re.I,
)
_READ = re.compile(
    r"\b(?:what (?:do|can|did|does|you)|how many|how much|tell me what|read|check|show me|verify)\b",
    re.I,
)
_REQUEST = re.compile(
    r"\b(?:test|check|press|pressing|try|count|measure|weigh|inspect|verify|show me|read)\b", re.I
)
_VALUE = re.compile(
    r"\b(?:shows?|reads?|says?|displays?|screen|menu|level|indicator|label|total|counted|\d+)\b",
    re.I,
)
_SOUND = re.compile(
    r"\b(?:beep\w*|buzz\w*|whirr?\w*|hum\w*|ding\w*|click\w*|alarm|chime|ring\w*|bell|motor)\b",
    re.I,
)
_FILLER = re.compile(r"(?:ok(?:ay)?|yes|no|yeah|sure|there|done|right|thanks|uh|hmm)[.!, ]*", re.I)
_COMMON = set(
    "the this that from into with your can you see what how one same now then again".split()
)


def _terms(e):
    text = e.text.partition(" ")[2] if e.kind == "action" else e.text
    return set(re.findall("[a-z]{3,}", text.lower())) - _COMMON


def _speech_boundaries(events):
    """Find the full span around a boundary that would split a transcribed utterance."""
    starts, ends = [], []
    for e in events:
        if e.kind != "speech":
            continue
        if ends and e.start < ends[-1]:
            ends[-1] = max(ends[-1], e.end)
        else:
            starts.append(e.start)
            ends.append(e.end)

    def span(t):
        i = bisect_left(starts, t) - 1
        return (starts[i], ends[i]) if i >= 0 and t < ends[i] else (t, t)

    return span


def _verification(e, after):
    """Return a provisional check, its rank and the last required outcome event."""
    if e.error or e.kind == "sound":
        return None
    reports = [
        r
        for r in after
        if r.kind == "speech"
        and r.speaker != "instructor"
        and r.start >= e.end
        and not r.error
        and "?" not in r.text
        and not _FILLER.fullmatch(r.text)
    ]
    if e.kind == "speech":
        if _READ.search(e.text) and reports and reports[0].start <= e.end + 6:
            return "request_readback", 8, reports[0]
        if e.speaker == "operator" and "?" not in e.text and _VALUE.search(e.text):
            return "reported_reading", 5, e
        return None
    if _FIX.search(e.text):
        return None
    for name, rank, pattern in _CHECKS:
        if not pattern.search(e.text):
            continue
        if name in ("actuation", "physical_test"):
            for s in after:
                if (
                    s.kind == "sound"
                    and s.start <= e.end + 3
                    and _SOUND.search(s.text.replace("_", " "))
                ):
                    return "device_response", 9, s
        if reports and reports[0].start <= e.end + 4 and _VALUE.search(reports[0].text):
            return name + "_result", rank + 2, reports[0]
        return name, rank, e
    return None


def _windows(rec, src):
    if not rec.events:
        return
    lower = src.offset
    bounds = [v for v in (src.end, rec.duration) if v is not None]
    upper = min(bounds) if bounds else max(e.end for e in rec.events)
    rows = [e for e in rec.events if lower <= e.start < e.end <= upper]
    starts = [e.start for e in rows]
    path = str(src.file.resolve())
    speech = _speech_boundaries(rec.events)
    for i, check in enumerate(rows):
        following = rows[i + 1 : bisect_right(starts, check.end + 6)]
        match = _verification(check, following)
        if not match:
            continue
        rule, score, result = match
        # Keep the complete inspection and its result, with enough original footage
        # on each side to check what was already visible or audible before it.
        ready = max(check.end, result.end)
        left, right = speech(min(upper, round(ready + 2, 5)))
        end = left if left >= ready else right
        if end > upper:
            continue
        earliest = max(lower, end - 40)
        left, right = speech(max(earliest, round(check.start - 15, 5)))
        start = left if left >= earliest else right
        before = rows[bisect_left(starts, start) : i]
        # A spoken prompt may overlap the action or immediately precede it.
        # Move back across the entire utterance instead of clipping its words.
        onset = check.start
        for r in reversed(before):
            if r.kind == "speech" and (
                r.end > onset
                or (r.speaker == "instructor" and onset - r.end <= 2 and _REQUEST.search(r.text))
            ):
                onset = r.start
        interval = rows[bisect_left(starts, start) : bisect_left(starts, end)]
        # Reject repairs between the candidate observation and its verification.
        # A later measurement cannot establish the state before a repair.
        resets = [
            r.end
            for r in interval
            if r.kind == "action" and _FIX.search(r.text) and r.start < ready
        ]
        if resets:
            start = speech(max(resets))[1]
        target = _terms(check) | _terms(result)
        prior = [
            r
            for r in before
            if start <= r.start
            and r.end <= onset
            and not _FILLER.fullmatch(r.text)
            and (r.kind != "sound" or _terms(r) & target)
        ]
        if not prior:
            continue
        same = [r for r in prior if _terms(r) & target]
        if rule.startswith("exposure") and not same:
            continue
        if (
            rule == "actuation"
            and not same
            and not re.search(
                r"\b(?:button|switch|motor|remote|machine|alarm|lever)\b", check.text, re.I
            )
        ):
            continue
        # Reserve roughly three seconds for interaction. Keep a whole target-linked
        # observation where possible. A short gap is a proposal, never a timing label.
        earliest_cut = max(round(start + 1, 5), min(r.end for r in same or prior))
        left, right = speech(max(round(onset - 3.2, 5), earliest_cut))
        cut = left if left >= earliest_cut else right
        if cut > onset or end - cut < 0.35:
            continue
        score += 4 * bool(same) + int(onset - cut >= 3)
        ids = [rec.dataset, rec.video, check.id, result.id, start, cut, end]
        key = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:20]
        yield (
            score,
            {
                "id": "s4_" + key,
                "dataset": rec.dataset,
                "video_id": rec.video,
                "file": path,
                "offset_s": lower,
                "start_s": start,
                "cut_s": cut,
                "end_s": end,
                "events": [r.data() for r in interval if start <= r.start and r.end <= end],
                "rule": rule,
            },
        )


def discover(roots: list[Path], out: Path, dataset="auto", per_video=3):
    """Index private, source-clock candidates with media. No model or FFmpeg calls."""
    if dataset not in ("auto", *DATASETS) or type(per_video) is not int or per_video < 1:
        raise ValueError("select a supported dataset and positive per_video")
    out = Path(out).resolve()
    if any(Path(root).resolve().is_relative_to(out) for root in roots):
        raise ValueError("dataset roots must be outside the output tree")
    corpus = Corpus(roots, out, dataset)
    stats, rules = defaultdict(Counter), Counter()
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for rec in corpus.recordings():
        identity = (rec.dataset, rec.video)
        if identity in seen:
            continue
        seen.add(identity)
        counts = stats[rec.dataset]
        counts["recordings"] += 1
        sources = [
            s
            for s in corpus.sources(rec.video)
            if s.file.is_file() and not s.file.resolve().is_relative_to(out)
        ]
        if not sources:
            counts["missing_media"] += 1
            continue
        counts["located_recordings"] += 1
        candidates = (item for src in sources for item in _windows(rec, src))
        chosen = []
        for _, row in sorted(candidates, key=lambda x: (-x[0], x[1]["cut_s"], x[1]["id"])):
            if any(abs(row["cut_s"] - t) < 6 for t in chosen):
                continue
            groups[len(chosen)][rec.dataset].append(row)
            chosen.append(row["cut_s"])
            counts["candidates"] += 1
            rules[row["rule"]] += 1
            if len(chosen) == per_video:
                break

    summary = {
        "datasets": dict(stats),
        "missing_media": sum(c["missing_media"] for c in stats.values()),
        "candidates": sum(rules.values()),
        "by_rule": dict(rules),
        "requests": 0,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "mining_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    # Small downstream limits should still sample different datasets and videos.
    return (
        row
        for group in groups.values()
        for batch in zip_longest(*group.values())
        for row in batch
        if row is not None
    )
