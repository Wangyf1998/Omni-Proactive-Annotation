"""Reproduce the R089 collection example. All output is private reference data."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load():
    spec = json.loads((HERE / "r089.json").read_text(encoding="utf-8"))
    src = spec["source"]
    audit = ROOT / "reports/replay/audit.jsonl"
    with audit.open(encoding="utf-8-sig") as stream:
        rows = [row for row in map(json.loads, stream) if row["id"] == src["audit_id"]]
    require(len(rows) == 1, "expected one R089 source row")
    row = rows[0]
    case = row["candidate"]
    require([case["dataset"], case["video_id"]] == src["split_group"], "wrong video")
    require(row["status"] == "ok" and case["mode"] == src["mode"], "wrong source status")
    require(
        row["interaction"]["feedback"]["provenance"] == "authored_from_evidence",
        "the R089 reply must be labeled as reconstructed",
    )
    media = (ROOT / "examples/HoloAssist-SFT").resolve()
    for name in ("prefix", "supplement", "full"):
        path = (media / case["files"][name]["file"]).resolve()
        require(path.is_relative_to(media), "unexpected media path")
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == row["hashes"][name],
            f"media hash mismatch: {name}",
        )
    return spec, row


def replay(spec, row):
    """Finite reference policy. Environment-only metadata never enters a policy input."""
    src, task, sim = spec["source"], spec["task"], spec["simulation"]
    worlds, questions = spec["worlds"], spec["questions"]
    require(
        spec["purpose"] == "demo" and spec["review"]["training_eligible"] is False,
        "this fixture is for demonstration only",
    )
    require(task["max_asks"] == 1 and sim["delivery_ms"] == 0, "unsupported demo settings")
    require(len(worlds) == 2 and [w["id"] for w in worlds] == ["A", "B"], "bad pair")
    require(
        worlds[0]["origin"] == "authored_from_evidence"
        and worlds[1]["origin"] == "synthetic_counterfactual",
        "wrong provenance",
    )
    require(
        [w["poured"] for w in worlds] == [True, False] and all(w["opened"] for w in worlds),
        "inconsistent coffee histories",
    )
    require(
        all(w["weight"] > 0 for w in worlds) and abs(sum(w["weight"] for w in worlds) - 1) < 1e-9,
        "invalid weights",
    )
    answers = [w["answer_after_milk"] for w in worlds]
    require(answers == ["nothing_missing", "missing_sweetener"], "incorrect answer keys")
    require(
        {q["id"]: q["fact"] for q in questions} == {"pour": "poured", "open": "opened"}
        and len(questions) == 2,
        "unknown question mapping",
    )
    require(
        sim["price_per_ask"] >= 0
        and sim["price_per_effort"] >= 0
        and all(q["effort"] >= 0 for q in questions),
        "negative price or effort",
    )

    facts = {f["id"]: f for f in row["evidence"]["facts"]}
    tick, deadline = task["tick_ms"], task["deadline_ms"]
    join, start = task["join_ms"], task["request_ms"]
    delay = sim["feedback_delay_ms"]
    require(tick > 0 and delay > 0 and delay % tick == 0, "use whole decision ticks")
    lo, hi = row["candidate"]["files"]["prefix"]["range_s"]
    require(
        round(lo * 1000) == join <= start < deadline <= round(hi * 1000), "clock outside replay"
    )
    for fid in src["hidden_facts"].values():
        require(facts[fid]["time_s"][-1] * 1000 < join, "hidden history overlaps prefix")
    audio = facts[src["audio_check"]]["time_s"]
    require(audio[0] * 1000 <= join and audio[-1] * 1000 >= deadline, "audio not audited")
    milk = facts[src["milk_fact"]]
    # V2 is a point observation. A frame at exactly t belongs to the next [t,t+tick) block.
    require(len(milk["time_s"]) == 1, "expected a milk frame")
    milk_ms = round(milk["time_s"][0] * 1000)
    ready = max(milk_ms + 1, round((milk["ready_s"] or 0) * 1000))
    trigger = next((t for t in range(start, deadline + 1, tick) if t >= ready), None)
    require(trigger is not None, "milk never becomes observable")

    def responses(q):
        return [spec["feedback_by_value"][str(w[q["fact"]]).lower()] for w in worlds]

    def evaluate(t, q=None):
        # Choose one answer per observable feedback class, never per hidden world.
        when = max(t + delay, trigger) if q else t
        timely = trigger <= when <= deadline
        replies = responses(q) if q and timely else [None, None]
        cost = sim["price_per_ask"] + q["effort"] * sim["price_per_effort"] if q else 0
        paths = []
        for w, reply in zip(worlds, replies):
            compatible = [v for v, f in zip(worlds, replies) if f == reply]
            chosen = (
                max(
                    compatible,
                    key=lambda v: (v["weight"], v["answer_after_milk"] == sim["tie_break"]),
                )["answer_after_milk"]
                if when <= deadline
                else None
            )
            success = int(timely and chosen == w["answer_after_milk"])
            paths.append(
                {
                    "world": w["id"],
                    "feedback": reply,
                    "answer": chosen,
                    "success": success,
                    "asks": int(q is not None),
                    "effort": q["effort"] if q else 0,
                    "cost": cost,
                    "return": round(success - cost, 8),
                    "u_eligible": bool(q and timely and len(compatible) == 1),
                }
            )
        seq = [{"ms": t, "action": "ASK", "question": q["id"]}] if q else []
        if q and t + delay <= deadline:
            seq.append({"ms": t + delay, "event": "feedback"})
            seq.extend({"ms": s, "action": "WAIT"} for s in range(t + delay, when, tick))
        seq.append(
            {"ms": when, "action": "RESPOND"}
            if when <= deadline
            else {"ms": deadline, "event": "timeout"}
        )
        value = sum(w["weight"] * p["return"] for w, p in zip(worlds, paths))
        return {"events": seq, "branches": paths, "value": round(value, 8)}

    @lru_cache(maxsize=None)
    def options(t):
        rows = {"RESPOND": evaluate(t)}
        if t + tick <= deadline:
            # WAIT commits only one tick. The same reference can still ask later.
            later = max(options(t + tick).values(), key=lambda r: r["value"])
            rows["WAIT"] = {**later, "events": [{"ms": t, "action": "WAIT"}] + later["events"]}
        for q in questions:
            rows["ASK/" + q["id"]] = evaluate(t, q)
        return rows

    result = []
    for t in task["probes_ms"]:
        require(start <= t < deadline and (t - start) % tick == 0, "bad probe")
        rows = options(t)
        qi = {k[4:]: r["value"] for k, r in rows.items() if k.startswith("ASK/")}
        qp = {k: rows[k]["value"] for k in ("WAIT", "RESPOND")}
        qp["ASK"] = max(qi.values())
        best = max(qp.values())
        for key, path in rows.items():
            family = key.split("/")[0]
            result.append(
                {
                    "purpose": "demo",
                    "sampling": "forced_reference",
                    "probe_ms": t,
                    "first": key,
                    "Q_P": qp,
                    "Q_I": qi,
                    **path,
                    "best_actions": [k for k, v in qp.items() if v == best],
                    "P_regret": round(best - qp[family], 8),
                    "I_regret": round(qp["ASK"] - path["value"], 8) if family == "ASK" else None,
                    "i_eligible": family == "ASK" and t + delay <= deadline,
                }
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new, private reference JSONL file")
    args = parser.parse_args()
    records = replay(*load())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as out:
            for r in records:
                print(json.dumps(r, allow_nan=False), file=out)
    print("DEMO ONLY    first action      Qref   P loss   I loss")
    for r in records:
        i = "-" if r["I_regret"] is None else f"{r['I_regret']:.2f}"
        print(
            f"{r['probe_ms'] / 1000:8.2f}     {r['first']:12}   {r['value']:5.2f}"
            f"    {r['P_regret']:.2f}     {i}"
        )
