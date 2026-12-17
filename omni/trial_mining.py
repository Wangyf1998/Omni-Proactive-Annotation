"""Batched retrieval using only source annotations, prior to any clip processing."""

from . import pilot
from .trial_language import DEFINITIONS, stage_prompt
from .trial_api import TrialFailure
from .trial_clock import REACTION_SECONDS, STEP_SECONDS


BATCH_SIZE = 16
S4_BATCHES = 3
# The decision must be strictly after the last necessary context boundary.
MIN_SPACE_MS = round(1000 * (REACTION_SECONDS + STEP_SECONDS))


def miner_prompt(language):
    return stage_prompt("miner", language).replace("{min_space_ms}", str(MIN_SPACE_MS))


# Kept for the Chinese offline annotation guide.
MINE = miner_prompt("zh")


def _video(row):
    return row["source"]["dataset"], row["source"]["video"]


def pool_groups(pool, scenes):
    """Reproduce the original first draws, even if S4 precedes the other strata."""
    groups, reserved = {}, set()
    for scene in scenes:
        rows = [r for r in pool if r["stratum"] == scene and _video(r) not in reserved]
        picked = pilot.sample(rows, BATCH_SIZE, "isolated-trial-01-" + scene)
        reserved.update(map(_video, picked))
        groups[scene] = {f"w{i}": row for i, row in enumerate(picked)}

    if "S4" in groups:
        group = groups["S4"]
        extra = [r for r in pool if r["stratum"] == "S4" and _video(r) not in reserved]
        picked = pilot.sample(extra, BATCH_SIZE * (S4_BATCHES - 1), "isolated-trial-01-S4-extra")
        group.update({f"w{i}": row for i, row in enumerate(picked, start=len(group))})
    return groups


def event_index(row):
    """Original IDs survive dropped events. A clipped interval isn't proof of a boundary."""
    a, b = row["start"], row["end"]
    result = []
    for i, (lo, hi, kind, text) in enumerate(row["events"]):
        if lo >= b or hi <= a:
            continue
        event = dict(id=f"e{i}", start=round(max(lo, a) - a, 3), end=round(min(hi, b) - a, 3),
                     kind=kind, text=str(text)[:200])
        if lo < a or hi > b:
            event["clipped"] = True
        result.append(event)
    return result


def _timing(pick, index):
    by_id = {e["id"]: e for e in index}
    ids = pick.get("events")
    context = pick.get("context")
    if context is None:
        context = []
    bounds = [pick[k] for k in ("trigger", "deadline", "first_leak") if pick.get(k) is not None]
    if not isinstance(ids, list) or not ids or not isinstance(context, list):
        return "invalid"
    if not all(isinstance(k, str) and k in by_id for k in ids + context + bounds):
        return "invalid"
    if len(set(context)) != len(context):
        return "invalid"
    if not context or not bounds or any(by_id[k].get("clipped") for k in context + bounds):
        return "unknown"
    lower_ms = max(round(1000 * by_id[k]["end"]) for k in context)
    upper_ms = min(round(1000 * by_id[k]["start"]) for k in bounds)
    return "too_short" if upper_ms - lower_ms < MIN_SPACE_MS else "ok"


def iter_picks(scene, group, call, log, *, language='zh'):
    """Yield usable proposals in rank order. Only request a new batch on exhaustion."""
    instruction = miner_prompt(language)
    keys = list(group)[:BATCH_SIZE * (S4_BATCHES if scene == "S4" else 1)]
    for offset in range(0, len(keys), BATCH_SIZE):
        batch = offset // BATCH_SIZE + 1
        step = "mine" if batch == 1 else f"mine_{batch}"
        windows = {k: event_index(group[k]) for k in keys[offset:offset + BATCH_SIZE]}
        reply = call("miner", step, instruction,
                     dict(scene=scene, definition=DEFINITIONS[language][scene], windows=windows))
        picks = reply.get("picks") if isinstance(reply, dict) else None
        if not isinstance(picks, list):
            raise TrialFailure(step, "缺少候选列表。")
        stats = dict(batch=batch, windows=len(windows), picks=len(picks), eligible=0,
                     too_short=0, unknown=0, invalid=max(0, len(picks)-3))
        seen, candidates = set(), []
        for pick in picks[:3]:
            key = pick.get("window") if isinstance(pick, dict) else None
            if not isinstance(key, str) or key not in windows or key in seen:
                stats["invalid"] += 1
                continue
            status = _timing(pick, windows[key])
            if status != "ok":
                stats[status] += 1
            if status in ("invalid", "too_short"):
                continue
            seen.add(key)
            candidates.append((key, pick, windows[key]))
        stats["eligible"] = len(candidates)  # unknown is a subset, deferred to AV verification.
        log.append(stats)
        yield from candidates
