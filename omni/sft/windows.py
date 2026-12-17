"""Materialize contrastive SFT windows with causal inputs, masks, and reproducible sampling."""

from copy import deepcopy
from random import Random


def first_needed(steps, ids, facts):
    """Keep required evidence even when a random crop would remove it."""
    starts = [facts[k]["time_s"][0] for k in ids]
    for i, step in enumerate(steps):
        for item in step["inputs"]:
            if item["modality"] == "audio_video":
                lo, hi = item["source_interval"]
                if any(lo <= start < hi for start in starts):
                    return i
    return len(steps)


def sample_window(row, target, name, ids, facts, seed):
    seq = row["trajectory"]
    rng = Random(f"{seed}:{row['id']}:{name}")
    stop = next((i for i in range(target + 1, len(seq)) if seq[i]["gate"] == "R"), len(seq))
    # At the paired ASK/S comparison stop exactly at t0, before the reply.
    end = target if name == "ask" else min(target + rng.randint(0, 4), stop - 1)
    length = end + 1 if end < 10 else rng.randint(10, min(30, end + 1))
    sampled = end + 1 - length
    begin = min(sampled, target, first_needed(seq[: target + 1], ids, facts))
    history = []
    for step in seq[:begin]:
        history.extend(x for x in step["inputs"] if x["modality"] == "text")
        if "response" in step:
            history.append(step["response"])
    window = deepcopy(seq[begin : end + 1])
    for step in window:
        positive = step["step"] == target + 1
        step["control_loss"] = int(positive or step["gate"] == "S")
        step["text_loss"] = int(positive)
    return {
        "id": row["group_id"] + "/" + name,
        "group_id": row["group_id"],
        "split_group": row["split_group"],
        "variant": name,
        "history": history,
        "target_step": target + 1,
        "extended_for_evidence": begin < sampled,
        "steps": window,
    }


def instances(rows, action, evidence, seed):
    dialogue, direct = rows
    facts = {f["id"]: f for f in evidence["facts"]}
    ask_idx, use_idx = (i for i, s in enumerate(dialogue["trajectory"]) if s["gate"] == "R")
    visible = action["visible_ids"]
    ask = sample_window(dialogue, ask_idx, "ask", visible, facts, seed)
    # Hold the same observations/time fixed and withhold the request. This is a synthetic
    # no-active-task contrast. Do not create fictional recorded cancellation speech.
    inactive = deepcopy(ask)
    inactive.update(id=dialogue["group_id"] + "/inactive", variant="inactive")
    comparison = inactive["steps"][-1]
    comparison["inputs"] = [x for x in comparison["inputs"] if x["type"] != "instruction"]
    comparison.pop("response")
    comparison.update(gate="S", text_loss=0)
    restored = action["held_out_ids"] if action["feedback"]["format"] == "video" else []
    use = sample_window(dialogue, use_idx, "use", visible + restored, facts, seed)
    answer = sample_window(
        direct, direct["timing"]["t0"] - 1, "direct", action["support_ids"], facts, seed
    )
    return [ask, inactive, use, answer]


def batch_weights(batch):
    """Call after collating windows, before expanding gates into model-specific tokens."""
    active = [s["gate"] for item in batch for s in item["steps"] if s["control_loss"]]
    r, s = active.count("R"), active.count("S")
    if s and not r:
        raise ValueError("mix inactive windows with at least one positive window per batch")
    silence = r / s if s else 0.0
    return [
        [step["control_loss"] * (1.0 if step["gate"] == "R" else silence) for step in item["steps"]]
        for item in batch
    ]
