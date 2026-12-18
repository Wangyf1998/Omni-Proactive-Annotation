"""Validate frozen episode.v2 deliveries. Only public_fields() reaches a model."""

import hashlib
import json
import math
import re
from collections import defaultdict

from ..sft.media import digest, probe
from .metrics import LABELS, compute

V2_CHOICES = {
    "继续观察，暂不说话。": "WAIT",
    "主动向用户请求补充证据。": "ASK",
    "现在就完成用户委托。": "RESPOND",
}


def encoded(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def fingerprint(obj):
    return hashlib.sha256(encoded(obj).encode()).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def index(rows):
    result = {}
    for row in rows:
        uid = row["id"]
        if not isinstance(uid, str) or not uid or uid in result:
            raise ValueError("missing or duplicate task id")
        result[uid] = row
    return result


def time_ok(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def public_fields(item):
    # Do not serialize the dataset row, private key, file path, task ID, split or scene.
    return {
        "messages": [{k: m[k] for k in ("at_s", "role", "text")} for m in item["messages"]],
        "prompt_at_s": item["prompt_at_s"],
        "prompt": item["prompt"],
        "options": item["options"],
    }


def check_row(item, key):
    end = item["prompt_at_s"]
    if (
        not time_ok(end)
        or not end
        or not isinstance(item["prompt"], str)
        or not item["prompt"].strip()
    ):
        raise ValueError("missing prompt or invalid cutoff")
    last = 0
    for m in item["messages"]:
        t = m["at_s"]
        if (
            m["role"] not in ("user", "assistant")
            or not isinstance(m["text"], str)
            or not m["text"].strip()
            or not time_ok(t)
            or not last <= t <= end
        ):
            raise ValueError("invalid, unordered or post-cut dialogue")
        last = t
    opts = item["options"]
    task = key["task"]
    answer = key["answer"]
    if task in ("P", "I"):
        letters = "ABC" if task == "P" else "ABCD"
        if (
            not isinstance(opts, dict)
            or set(opts) != set(letters)
            or answer.get("letter") not in opts
            or not all(isinstance(x, str) and x.strip() for x in opts.values())
            or len(set(opts.values())) != len(letters)
        ):
            raise ValueError(f"bad {task} options or answer")
        if task == "P":
            derived = {i: V2_CHOICES.get(s) for i, s in opts.items()}
            key.setdefault("label_map", derived)
            if set(derived.values()) == set(LABELS) and key["label_map"] != derived:
                raise ValueError("inconsistent permutation of P labels")
            if set(key["label_map"].values()) != set(LABELS):
                raise ValueError("supply private P label_map for custom options")
    elif task == "U":
        if (
            opts is not None
            or not answer.get("reference")
            or not answer.get("require")
            or not isinstance(answer.get("reject"), list)
            or key.get("origin")
            not in {"recorded_requested", "recorded_spontaneous", "recorded_recheck",
                    "authored", "counterfactual"}
        ):
            raise ValueError("U requires a fixed reply source and rubric")
    else:
        raise ValueError("unknown evaluation task")


def validate_pairs(rows, keys, hashes):
    snapshots = {}
    pairs = defaultdict(list)
    for k in keys:
        row = rows[k["id"]]
        base = k["episode_id"], k["probe"]
        if k["task"] != "U":
            sig = hashes[row["media"]], row["messages"], row["prompt_at_s"]
            if snapshots.setdefault(base, sig) != sig:
                raise ValueError("P and I require identical prefix and dialogue")
        elif k.get("pair_id"):
            pairs[(*base, k["pair_id"])].append((row, k))
    for group in pairs.values():
        if len(group) != 2:
            raise ValueError("unpaired U key")
        (a, k), (b, other) = group
        left, right = public_fields(a), public_fields(b)
        ma, mb = left["messages"], right["messages"]
        if (
            not ma
            or not mb
            or ma[-1]["role"] != "user"
            or mb[-1]["role"] != "user"
            or ma[-1].pop("text") == mb[-1].pop("text")
            or hashes[a["media"]] != hashes[b["media"]]
            or left != right
            or k["answer"]["reference"] == other["answer"]["reference"]
            or {k["origin"], other["origin"]} != {"authored", "counterfactual"}
        ):
            raise ValueError("a matched pair must change only the reply and have distinct targets")


def load(data, media, split, ffmpeg):
    rows = index(read(data / "inputs.json"))
    keys = index(read(data / "private_keys.json"))
    if rows.keys() != keys.keys():
        raise ValueError("input/key IDs do not match")
    groups = {}
    for k in keys.values():
        for g in ("episode_id", "source_group"):
            if k.get(g) and groups.setdefault((g, k[g]), k["split"]) != k["split"]:
                raise ValueError("an episode or source crosses splits")
    keys = [k for k in keys.values() if k["split"] == split]
    if not keys:
        raise ValueError("empty split. Use --split pilot only for pilot examples")
    checksums = read(media / "checksums.json")
    hashes = {}
    durations = {}
    selected = {}
    for k in keys:
        if k["status"] != "accepted" and not (split == "pilot" and k["status"] == "preview_only"):
            raise ValueError("unapproved item in selected split")
        r = rows[k["id"]]
        check_row(r, k)
        name = r["media"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+\.mp4", name):
            raise ValueError("use only local, pre-cut MP4 basenames")
        path = (media / name).resolve()
        if not path.is_relative_to(media.resolve()):
            raise ValueError("media outside root")
        if name not in hashes:
            actual = digest(path)
            if checksums.get(name) != actual:
                raise ValueError("unverified media or checksum mismatch")
            hashes[name] = actual
        sha = hashes[name]
        if sha not in durations:
            probe(ffmpeg, path, r["prompt_at_s"])
            durations[sha] = r["prompt_at_s"]
        elif durations[sha] != r["prompt_at_s"]:
            raise ValueError("same media with inconsistent cut times")
        selected[r["id"]] = r
    validate_pairs(selected, keys, hashes)
    compute(keys, {})
    return selected, keys, hashes
