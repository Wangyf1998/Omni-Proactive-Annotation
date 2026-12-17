"""Independent inference and adjudication, with a process-wide cap and resumable outputs."""

import json
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from ..sft.media import digest
from .backends import RUBRIC, generate, prompt
from .data import encoded, fingerprint, index, public_fields, read, write
from .metrics import compute


def lines(path):
    return index(
        json.loads(line) for line in path.read_text("utf-8-sig").splitlines() if line.strip()
    )


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(encoded(row) + "\n" for row in rows), encoding="utf8")
    tmp.replace(path)


def letter(text, options):
    match = re.fullmatch(r"\s*([A-Da-d])[\.\。]?\s*", text)
    return match[1].upper() if match and match[1].upper() in options else "INVALID"


def judge_data(row, answer, prediction):
    return encoded(
        {
            "task": public_fields(row),
            "grading": {
                k: answer[k] for k in ("reference", "require", "reject", "fields") if k in answer
            },
            "prediction": prediction,
        }
    )


def verdict(text):
    doc = json.loads(text)
    if (
        not isinstance(doc, dict)
        or doc.get("verdict") not in ("pass", "fail", "review")
        or not isinstance(doc.get("reason"), str)
        or not doc["reason"].strip()
    ):
        raise ValueError("invalid judge response")
    return doc


class Requests:
    """Inputs are prevalidated. Reserve slots in input order before starting workers."""

    def __init__(self, workers, cap, ffmpeg):
        self.workers = workers
        self.remaining = cap
        self.ffmpeg = ffmpeg
        self.attempts = 0

    def batch(self, path, svc, jobs, grading=False):
        # Keep only one committed record per ID. The digest also binds the actual prompt.
        existing = lines(path) if path.exists() else {}
        cached = {}
        queued = []
        for uid, text, clip, sha in jobs:
            token = fingerprint([svc.identity(), text, sha, RUBRIC if grading else "av-v1"])
            if uid in existing and existing[uid].get("key") == token:
                cached[uid] = existing[uid]
            elif self.remaining is None or self.remaining > 0:
                queued.append((uid, text, clip, sha, token))
                if self.remaining is not None:
                    self.remaining -= 1

        def task(job):
            uid, text, clip, sha, token = job
            try:
                if clip and digest(clip) != sha:
                    raise ValueError("media has changed")
                result = generate(svc, text, clip, self.ffmpeg)
                record = verdict(result) if grading else {"prediction": result}
                return {"id": uid, "key": token, **record}
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                return {
                    "id": uid,
                    "error": str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__,
                }

        hits = len(cached)
        errors = []
        self.attempts += len(queued)
        save(path, cached.values())
        with (
            path.open("a", encoding="utf8") as f,
            ThreadPoolExecutor(max_workers=self.workers) as pool,
        ):
            for record in pool.map(task, queued):
                if "error" in record:
                    errors.append(record)
                    continue
                cached[record["id"]] = record
                f.write(encoded(record) + "\n")
                f.flush()
        save(path.with_name(path.stem + "-errors.jsonl"), errors)
        return cached, {"cache_hits": hits, "attempts": len(queued), "errors": len(errors)}


def predict(rows, media, hashes, model, out, budget):
    jobs = (
        (uid, prompt(row), media / row["media"], hashes[row["media"]]) for uid, row in rows.items()
    )
    return budget.batch(out / "predictions.jsonl", model, jobs)


def evaluate(rows, keys, predictions, out, budget, judge=None, reviews=None):
    unknown = predictions.keys() - rows.keys()
    if unknown:
        raise ValueError("prediction IDs outside selected split")
    review = lines(reviews) if reviews else {}
    outcomes = {}
    grading = {}
    unresolved = {}
    key_by_id = index(keys)
    for uid, pr in predictions.items():
        text = pr["prediction"]
        if not isinstance(text, str):
            raise ValueError("prediction must be a string")
        row = rows[uid]
        if row["options"]:
            outcomes[uid] = letter(text, row["options"])
            continue
        answer = key_by_id[uid]["answer"]
        rubric = judge_data(row, answer, text)
        token = fingerprint(rubric)
        if uid in review:
            doc = review.pop(uid)
            if doc.get("review_key") != token or not isinstance(doc.get("correct"), bool):
                raise ValueError("use the exported review_key and boolean correct")
            outcomes[uid] = doc["correct"]
            grading[uid] = "manual"
        elif not text.strip():
            outcomes[uid] = False
            grading[uid] = "blank"
        elif text.strip() == answer["reference"].strip():
            outcomes[uid] = True
            grading[uid] = "exact"
        else:
            unresolved[uid] = (rubric, token)
    if review:
        raise ValueError("review has unknown or non-U prediction IDs")
    stats = {}
    if judge:
        jobs = ((uid, rubric, None, None) for uid, (rubric, _) in unresolved.items())
        verdicts, stats = budget.batch(out / "judge.jsonl", judge, jobs, True)
        for uid, v in verdicts.items():
            if v["verdict"] != "review":
                outcomes[uid] = v["verdict"] == "pass"
                grading[uid] = "judge"
    save(
        out / "pending-review.jsonl",
        (
            {"id": uid, "review_key": token, "correct": None, **json.loads(rubric)}
            for uid, (rubric, token) in unresolved.items()
            if uid not in outcomes
        ),
    )
    save(
        out / "decisions.jsonl",
        (
            {
                "id": uid,
                "outcome": outcomes.get(uid),
                "scoring": grading.get(uid, "choice" if row["options"] else "pending"),
            }
            for uid, row in rows.items()
        ),
    )
    metrics = compute(keys, outcomes)
    metrics["grading"] = dict(Counter(grading.values()))
    metrics["missing_predictions"] = len(rows) - len(predictions)
    metrics["judge_requests"] = stats
    metrics["judge"] = judge.identity() if judge else None
    return metrics


def freeze(out, doc):
    path = out / "manifest.json"
    if path.exists() and read(path) != doc:
        raise ValueError(
            "different inputs, scoring keys, prompts or endpoint. Select a new output directory"
        )
    write(path, doc)
