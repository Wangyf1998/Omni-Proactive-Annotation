"""Produce a reproducible pool from the existing source event index, without reading media."""

import argparse
import collections
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "outputs"
BASE = ROOT / "Omni-Proactive-CandidatePipeline"


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def compact(e):
    return [
        round(e["start"], 2),
        round(e["end"], 2),
        e.get("speaker") or e.get("kind") or e["role"],
        e["text"].strip()[:210],
    ]


def context(rec, lo, hi):
    timeline = []
    for e in rec["events"]:
        if e["start"] >= hi or e["end"] <= lo:
            continue
        attr = e["attributes"]
        if e["label"] == "Conversation":
            typ = (
                "instructor"
                if attr.get("Conversation Purpose", "").startswith("instructor")
                else "operator"
            )
            text = attr.get("Transcription") or ""
        elif e["label"] == "Fine grained action":
            typ, text = "action", str(attr.get("Verb", "")) + " " + str(attr.get("Noun", ""))
        else:
            continue
        if text.strip():
            timeline.append([round(e["start"], 2), round(e["end"], 2), typ, text.strip()[:210]])
    return sorted(timeline)


def build():
    held = {
        ("holo", r["recording"])
        for r in rows(ROOT / "Omni-Proactive-四场景实片试标/annotations/recordings.jsonl")
    }
    with (ROOT / "Omni-Proactive-原始标注试筛/review.csv").open(encoding="utf-8-sig") as f:
        held.update(("holo", r["录像"]) for r in csv.DictReader(f))
    held.update((r["dataset"], r["video"]) for r in rows(BASE / "trial/ready.jsonl"))
    idx = json.loads((BASE / "cache/holo/tar_records.json").read_text(encoding="utf-8-sig"))[
        "records"
    ]
    seen = set()
    out = []

    def add(db, v, scene, lo, hi, anchor, events, rid, url=""):
        if (db, v) in held or (db == "holo" and v not in idx) or hi - lo > 90 or not events:
            return
        key = (db, v, scene)
        if any((key, round(anchor) + t) in seen for t in range(-8, 9)):
            return
        seen.add((key, round(anchor)))
        src = {"dataset": db, "video": v}
        if db == "holo":
            src.update(idx[v])
        else:
            src["url"] = url
        out.append(
            dict(id=rid, source=src, stratum=scene, start=lo, end=hi, anchor=anchor, events=events)
        )

    for r in rows(BASE / "trial/pending.jsonl"):
        db, v = r["dataset"], r["video"]
        if db not in ("holo", "hd_epic", "captaincook") or r.get("control_hint"):
            continue
        add(
            db,
            v,
            r["scene"],
            r["start"],
            r["end"],
            r["anchor"],
            [compact(e) for e in r["events"]],
            r["id"],
            r["url"],
        )
    # Broaden conflict retrieval beyond the old hand-written patterns. A negation
    # or different numeral alone is never a label. Only API assessment can shortlist it.
    opposing = [
        {"on", "off"},
        {"left", "right"},
        {"open", "closed"},
        {"locked", "unlocked"},
        {"full", "empty"},
        {"in", "out"},
        {"up", "down"},
    ]
    count = set("one two three four five six seven eight nine ten".split())
    change = re.compile(
        r"\b(?:actually|wait|double.check|thought|sure|really|sorry|count|check|again|correct|wrong|instead|but|didn.t|no|isn.t|says|said)\b",
        re.I,
    )
    for rec in json.loads(
        (BASE / "cache/holo/holo-all-ranges.json").read_text(encoding="utf-8-sig")
    ):
        v = rec["video_name"]
        if v not in idx or ("holo", v) in held:
            continue
        talk = sorted(
            (e["start"], e["end"], e["attributes"].get("Transcription") or "")
            for e in rec["events"]
            if e["label"] == "Conversation"
        )
        for j, (t, _, s) in enumerate(talk):
            before = " ".join(x[2] for x in talk[max(0, j - 4) : j] if t - x[0] <= 22)
            after = " ".join(x[2] for x in talk[j + 1 : j + 6] if x[0] - t <= 25)
            if not before or not after or not change.search(" ".join([s, after])):
                continue
            a, b = (set(re.findall(r"[a-z]+|\d+", x.lower())) for x in (before, s))
            na, nb = ({k for k in w if k in count or k.isdigit()} for w in (a, b))
            if not (
                na and nb and na != nb or any(x & a and x & b and x & a != x & b for x in opposing)
            ):
                continue
            lo, hi = (
                max(0, round(t - 24, 2)),
                round(min(t + 26, max(e["end"] for e in rec["events"])), 2),
            )
            rid = "hx-" + hashlib.sha256(f"{v}:{t}".encode()).hexdigest()[:12]
            add("holo", v, "S4", lo, hi, t, context(rec, lo, hi), rid)
    assert not any((r["source"]["dataset"], r["source"]["video"]) in held for r in out)
    assert len({r["id"] for r in out}) == len(out)
    return out, held


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--outputs",
        type=Path,
        default=ROOT,
        help="Parent of the source indexes and exclusion lists",
    )
    p.add_argument(
        "--emit", action="store_true", help="ASCII JSON on stdout for piping directly to BJ2080"
    )
    args = p.parse_args()
    ROOT = args.outputs
    BASE = ROOT / "Omni-Proactive-CandidatePipeline"
    records, held = build()
    if args.emit:
        print(json.dumps(records, ensure_ascii=True, separators=(",", ":")))
    else:
        print("Excluded recordings:", len(held), "Candidate windows:", len(records))
        print(collections.Counter((r["source"]["dataset"], r["stratum"]) for r in records))
        print("New conflict hints:", sum(r["id"].startswith("hx-") for r in records))
