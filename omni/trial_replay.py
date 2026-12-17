"""Read-only structural replay of a v1 trial, never an annotation or API client."""
import argparse
import json
from pathlib import Path

from .trial_clock import key_ids, timeline, validate_anchors
from .trial_evidence import anchor_shape, normalize, public_table
from .trial_language import trace_inputs


def check_window(ip, raw, gap):
    # Simulate no new decisions. Only an unambiguous recorded association is eligible.
    duration = ip["duration"]
    observations = raw["evidence"]
    table = normalize(raw, ip["events"], duration)
    assert all(set(e) == {"id","start","end","modality","fact"} for e in public_table(table))
    aliases = {}
    for old, new in zip(observations, table):
        for ref in [old["id"], *new["source_event_ids"]]:
            aliases.setdefault(ref, set()).add(new["id"])
    unresolved, mapped = set(), set()

    def translate(ref):
        if ref is None:
            return None
        ids = aliases.get(ref, set())
        if len(ids) != 1:
            unresolved.add(ref)
            return None
        mapped.add(ref)
        return next(iter(ids))

    original = anchor_shape(gap["anchors"])
    anchors = {k: ([translate(a) for a in v] if isinstance(v, list) else translate(v))
               for k, v in original.items()}
    result = dict(canonical=len(table), unique_refs_resolved=len(mapped),
                  ambiguous_or_missing=len(unresolved))
    if unresolved:
        return dict(result, route="anchor_repair")
    try:
        must_time = key_ids(anchors)
    except ValueError as exc:
        return dict(result, route="anchor_repair", issue=str(exc))
    result["key_count"] = len(must_time)
    missing = 0
    for old, new in zip(observations, table):
        if new["id"] in must_time:
            t = old.get("evidence_ready")
            if type(t) in (int, float) and new["start"] <= t <= new["end"]:
                new["evidence_ready"] = t
            else:
                missing += 1
    if missing:
        return dict(result, route="locate", keys_to_localize=missing)
    return result, table, anchors


def replay(root):
    read = lambda p: json.loads(p.read_bytes())
    logs = {}
    for file in sorted((root/"requests").glob("*-request.json")):
        req = read(file)
        step = req["step"]
        if step not in ("mine","extract","gap"):
            continue
        sc = req["scene"]
        if step in logs.setdefault(sc, {}):
            raise ValueError("Replay requires one legacy trajectory per scene")
        ip = trace_inputs(req["prompt"])
        parsed = read(file.with_name(file.name.replace("request.json","result.json")))["parsed"]
        logs[sc][step] = (ip, parsed)
    out = {}
    for sc, steps in sorted(logs.items()):
        picks = len(steps["mine"][1]["picks"])
        if "gap" not in steps:
            out[sc] = dict(picks=picks, route="expand_pool" if sc=="S4" and not picks else "no_gap")
            continue
        ip, raw = steps["extract"]
        checked = check_window(ip, raw, steps["gap"][1])
        if isinstance(checked, dict):
            out[sc] = checked
            continue
        result, table, anchors = checked
        try:
            validate_anchors(sc, table, anchors)
        except ValueError as exc:
            out[sc] = dict(result, route="anchor_repair", issue=str(exc))
            continue
        try:
            timeline(sc, table, anchors, ip["duration"])
        except ValueError as exc:
            result.update(route="replace", issue=str(exc))
        else:
            result.update(route="prefix_eligible")
        out[sc] = result
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    print(json.dumps(replay(p.parse_args().root), ensure_ascii=False))
