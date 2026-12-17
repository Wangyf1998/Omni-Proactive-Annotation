"""Offline P/I/U metrics for the frozen episode.v2 keys. All scores are fractions."""

from collections import Counter, defaultdict
from math import fsum

SCENES = ("S1", "S2", "S3", "S4")
LABELS = ("WAIT", "ASK", "RESPOND")


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _mean(values):
    """Missing cells invalidate a fixed-denominator macro average."""
    values = list(values)
    if None in values:
        return None
    return _ratio(fsum(values), len(values))


def _tally(rows):
    return {
        "count": len(rows),
        "episodes": len({row["episode_id"] for row, _ in rows}),
        "pending": sum(value is None for _, value in rows),
    }


def _perception(rows):
    # Each episode contributes a total weight of one, even across different gold labels.
    n = Counter(row["episode_id"] for row, _ in rows)
    columns = (*LABELS, "INVALID", "PENDING")
    matrix = {label: dict.fromkeys(columns, 0.0) for label in LABELS}
    support = Counter()
    invalid = 0
    for row, value in rows:
        mapping = row["label_map"]
        answer = row["answer"]
        gold = answer["label"]
        if (
            set(mapping) != {"A", "B", "C"}
            or set(mapping.values()) != set(LABELS)
            or mapping.get(answer["letter"]) != gold
            or gold not in LABELS
        ):
            raise ValueError(f"invalid perception key or label_map for {row['id']}")
        pred = "PENDING" if value is None else mapping.get(value, "INVALID")
        invalid += pred == "INVALID"
        support[gold] += 1
        matrix[gold][pred] += 1 / n[row["episode_id"]]

    counts = _tally(rows)
    recall, f1 = {}, {}
    for label, cells in matrix.items():
        true = fsum(cells.values())
        predicted = fsum(row[label] for row in matrix.values())
        tp = cells[label]
        recall[label] = None if cells["PENDING"] else _ratio(tp, true)
        f1[label] = 2 * tp / (true + predicted) if true and not counts["pending"] else None
    return {
        **counts,
        "invalid": invalid,
        "support": {label: support[label] for label in LABELS},
        "confusion": matrix,
        "recall": recall,
        "f1": f1,
        "macro_f1": _mean(f1.values()),
    }


def _accuracy(rows):
    # Inputs here are booleans or pending. An unresolved case blocks the aggregate.
    by_episode = defaultdict(list)
    for row, score in rows:
        by_episode[row["episode_id"]].append(score)
    return {
        **_tally(rows),
        "correct": sum(value is True for _, value in rows),
        "accuracy": _mean(_mean(scores) for scores in by_episode.values()),
    }


def _inquiry(rows):
    scores = []
    invalid = 0
    for row, value in rows:
        letter = row["answer"]["letter"]
        if letter not in ("A", "B", "C", "D"):
            raise ValueError(f"invalid inquiry key for {row['id']}")
        invalid += value is not None and value not in ("A", "B", "C", "D")
        scores.append((row, None if value is None else value == letter))
    return {**_accuracy(scores), "invalid": invalid}


def _utilization(rows):
    factual, alternative = [], []
    groups = defaultdict(dict)
    for row, value in rows:
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"expected a boolean U verdict for {row['id']}")
        is_cf = row.get("origin") == "counterfactual"
        (alternative if is_cf else factual).append((row, value))
        if row.get("pair_id"):
            key = row["episode_id"], row["probe"], row["pair_id"]
            if is_cf in groups[key]:
                raise ValueError(f"duplicate branch in U pair {key}")
            groups[key][is_cf] = (row, value)

    scores = []
    for key, group in groups.items():
        if len(group) != 2:
            raise ValueError(f"incomplete U key pair {key}")
        row, a = group[False]
        _, b = group[True]
        scores.append((row, None if a is None or b is None else a and b))
    main = _accuracy(factual)
    pair = _accuracy(scores)
    pair["episode_pair_acc"] = pair.pop("accuracy")
    pair["pair_acc"] = None if pair["pending"] else _ratio(pair["correct"], pair["count"])
    pair["coverage"] = _ratio(pair["episodes"], main["episodes"])
    pair["branch_coverage"] = _ratio(pair["count"], main["count"])
    return main, _accuracy(alternative), pair


def _summary(rows):
    tasks = {t: [] for t in ("P", "I", "U")}
    for row, value in rows:
        tasks[row["task"]].append((row, value))
    main, alternative, pairs = _utilization(tasks["U"])
    all_tasks = [
        {row["episode_id"] for row, _ in subset if row.get("origin") != "counterfactual"}
        for subset in tasks.values()
    ]
    sources = {row.get("source_group") for row, _ in rows}
    return {
        **_tally(rows),
        "source_groups": None if None in sources else len(sources),
        "complete_episodes": len(set.intersection(*all_tasks)),
        "P": _perception(tasks["P"]),
        "I": _inquiry(tasks["I"]),
        "U": main,
        "U_counterfactual": alternative,
        "pairs": pairs,
    }


def compute(keys, outcomes):
    """Aggregate selected keys by ID, preserving missing outcomes in the denominators.

    P/I outcomes are letters or INVALID. U outcomes are adjudicated booleans.
    Missing IDs and None mean unfinished. Pair coverage uses distinct factual episodes.
    """
    rows, scenes, seen = [], {}, set()
    for key in keys:
        uid, episode, scene = key["id"], key["episode_id"], key["scene"]
        if uid in seen:
            raise ValueError(f"duplicate task ID {uid}")
        if scene not in SCENES or scenes.setdefault(episode, scene) != scene:
            raise ValueError(f"invalid or conflicting scene for episode {episode}")
        seen.add(uid)
        rows.append((key, outcomes.get(uid)))
    by_scene = {s: _summary([(k, v) for k, v in rows if k["scene"] == s]) for s in SCENES}
    macro = {
        name: _mean(summary[task][field] for summary in by_scene.values())
        for name, task, field in [
            ("P_macro_f1", "P", "macro_f1"),
            ("I_accuracy", "I", "accuracy"),
            ("U_accuracy", "U", "accuracy"),
            ("U_counterfactual_accuracy", "U_counterfactual", "accuracy"),
            ("pair_acc", "pairs", "pair_acc"),
        ]
    }
    return {"overall": _summary(rows), "by_scene": by_scene, "scene_macro": macro}
