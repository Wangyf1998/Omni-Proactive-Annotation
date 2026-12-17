"""ALIVE-style decision labels on a causal, segmented audio/video clock."""

from math import ceil

from .schema import ready


def sample(clip, role="environment", kind="observation", replay=False):
    """One decision after each second of source AV. Keep and mark short final blocks."""
    lo, hi = clip.range_s
    result = []
    for i in range(ceil(round(hi - lo, 8))):
        start, end = round(lo + i, 8), min(round(lo + i + 1, 8), hi)
        av = {
            "role": role,
            "type": kind,
            "modality": "audio_video",
            "file": clip.file,
            "source_interval": [start, end],
            "clip_interval": [i, round(end - lo, 8)],
            "use_audio": True,
        }
        if replay:
            av["playback"] = "replay"
        result.append({"inputs": [av], "gate": "S"})
    return result


def boundary(step):
    return step["inputs"][0].get("source_interval", [None, None])[1]


def locate(steps, facts, threshold=0):
    """A frame exactly at a right-open boundary belongs to the next block."""
    for i, step in enumerate(steps):
        end = boundary(step)
        if end >= threshold and all(end >= ready(f) and end > f["time_s"][0] for f in facts):
            return i
    raise ValueError("required evidence not present in the delivered blocks")


def user(kind, text):
    return {"role": "user", "type": kind, "modality": "text", "text": text}


def respond(step, kind, text):
    step.update(gate="R", response={"role": "assistant", "type": kind, "text": text})


def scripts(case, action, evidence):
    files = case.files
    facts = {f["id"]: f for f in evidence["facts"]}
    visible = [facts[k] for k in action["visible_ids"]]
    anchors = [facts[k] for k in action["query_anchor_ids"]]
    recovered = [facts[k] for k in action["held_out_ids"]]
    supports = [facts[k] for k in action["support_ids"]]
    query = case.query_s if case.query_s is not None else max(map(ready, anchors))
    prefix = sample(files["prefix"])
    ask = locate(prefix, visible, query)
    prefix = prefix[: ask + 1]
    prefix[ask]["inputs"].append(user("instruction", action["goal"]))
    respond(prefix[ask], "ask", action["ask"])

    if case.mode == "continuous":
        # No recorded reply duration. One text-arrival event, not one second of synthetic AV.
        feedback = [{"inputs": [user("feedback", action["feedback"]["payload"])], "gate": "S"}]
        use, arrival, ready_s = 0, "authored_text_event", None
        control = sample(files["full"])
        direct = locate(control, supports + visible, query)
    else:
        replay = case.mode == "replay"
        feedback = sample(files["supplement"], "user", "feedback", replay)
        use = locate(feedback, recovered)
        ready_s = max(map(ready, recovered))
        arrival = "reported_information" if case.mode == "report" else "observed_result"
        view = sample(files["prefix"])
        extra = sample(files["supplement"], replay=replay)
        if replay:
            control, direct = extra + view, len(extra) + ask
        else:
            control, direct = view + extra, len(view) + use
    respond(feedback[use], "answer", action["final_answer"])
    control[direct]["inputs"].append(user("instruction", action["goal"]))
    respond(control[direct], "answer", action["direct_answer"])

    def build(variant, steps, t0, answer, grounding):
        for i, step in enumerate(steps, 1):
            step["step"] = i
        timing = {
            "policy": "alive_adapted_v1",
            "decision_hz": 1,
            "clock": "ordered_input_steps",
            "t0": t0 + 1,
            "answer_step": answer + 1,
            "query_source_s": boundary(steps[t0]),
            "answer_source_s": boundary(steps[answer]),
            "alignment": grounding,
            "audio_target_loss": 0,
        }
        if variant == "dialogue":
            timing["t1" if case.mode in ("continuous", "report") else "t_star"] = answer + 1
        return {
            "schema": "omni.script.v2",
            "id": case.id + "/" + variant,
            "group_id": case.id,
            "split_group": [case.dataset, case.video_id],
            "timing": timing,
            "trajectory": steps,
        }

    dialogue = build(
        "dialogue",
        prefix + feedback,
        ask,
        len(prefix) + use,
        {
            "query_origin": "provided" if case.query_s is not None else "constructed",
            "query_ready_s": query,
            "query_anchor_ids": action["query_anchor_ids"],
            "feedback_origin": arrival,
            "evidence_ready_s": ready_s,
            "feedback_ids": action["feedback"]["support_ids"],
            "interval_end_fallback_ids": [
                f["id"]
                for f in anchors + recovered
                if len(f["time_s"]) == 2 and f.get("ready_s") is None
            ],
        },
    )
    direct_row = build(
        "direct",
        control,
        direct,
        direct,
        {
            "query_origin": "constructed_with_evidence",
            "support_ids": action["support_ids"],
        },
    )
    return [dialogue, direct_row]
