"""Seven stages. Only the text stages share requests across candidates."""

import json
import random
import shutil
import subprocess
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from .settings import HARD_MAX_CALLS, ID, MEDIA, TEXT, validate_models
from .stages import GAPS, prompt
from .stream import fetch_clip


def dump(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False)


def save(p, x):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(dump(x) + "\n", encoding="utf-8")
    tmp.replace(p)


def append(path, row):
    with path.open("a", encoding="utf-8") as fp:
        fp.write(dump(row) + "\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(b, why):
    if not b:
        raise Rejected(why)


class Rejected(Exception):
    pass


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def sample(rows, k, seed):
    # Round-robin across datasets after shuffling, one window per source video.
    groups = defaultdict(list)
    for x in sorted(rows, key=lambda x: x["id"]):
        groups[x["source"]["dataset"]].append(x)
    rng = random.Random(seed)
    for g in groups.values():
        rng.shuffle(g)
    out = []
    seen = set()
    while len(out) < k and any(groups.values()):
        for key, group in groups.items():
            if len(out) == k:
                break
            while group:
                x = group.pop()
                u = key, x["source"]["video"]
                if u not in seen:
                    out.append(x)
                    seen.add(u)
                    break
    return out


def cutmedia(ff, src, a, b, dst):
    require(0 <= a < b, "Bad clip boundary")
    subprocess.run(
        [
            str(ff),
            "-loglevel",
            "error",
            "-nostdin",
            "-xerror",
            "-threads",
            "3",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-vf",
            f"trim=start={a}:end={b},setpts=PTS-STARTPTS",
            "-af",
            f"atrim=start={a}:end={b},asetpts=PTS-STARTPTS",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-movflags",
            "+faststart",
            str(dst),
        ],
        check=True,
        timeout=120,
        capture_output=True,
    )
    subprocess.run(
        [
            str(ff),
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-i",
            str(dst),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-f",
            "null",
            "-",
        ],
        check=True,
        timeout=60,
        capture_output=True,
    )


class Pilot:
    def __init__(self, run, models, invoke, ffmpeg, limit):
        validate_models(models)
        if not callable(invoke) or type(limit) is not int or not 1 <= limit <= HARD_MAX_CALLS:
            raise ValueError("Select cloud API, model and request cap explicitly")
        self.d = Path(run)
        self.d.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name in ["media", "audit"]:
            (self.d / name).mkdir(mode=0o700)
        self.models, self.invoke, self.ff, self.limit = dict(models), invoke, ffmpeg, limit
        self.used = 0
        self.items = []
        self.screened = set()
        self.accepted = set()
        self._lock = Lock()
        self._failure = None
        self.flush()

    def flush(self):
        save(
            self.d / "demo.json",
            dict(
                run_id=self.d.name,
                model="分阶段配置",
                models=self.models,
                items=self.items,
                calls=self.used,
                screened=len(self.screened),
            ),
        )

    def call(self, stage, data, media=None, scene=None, mapping=None, *, candidate=None):
        if (stage in TEXT) != bool(mapping):
            raise RuntimeError("Missing or unexpected batch membership")
        if (media is not None) != (stage in MEDIA):
            raise RuntimeError("Incorrect modality for " + stage)
        model = self.models[stage]
        text = prompt(stage, data, scene)
        mh = digest(media) if media else None
        with self._lock:
            if self._failure is not None:
                raise RuntimeError(self._failure)
            if self.used >= min(self.limit, HARD_MAX_CALLS):
                raise RuntimeError("API request limit reached")
            self.used += 1
            req_id = f"r{self.used:04d}-" + uuid.uuid4().hex[:10]
        record = dict(
            id=req_id,
            model=model,
            stage=stage,
            batch=bool(mapping),
            media_sha256=mh,
            candidate=candidate,
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=0,
            provider_id=None,
            request_sha256=sha256(dump([model, text, mh]).encode()).hexdigest(),
        )
        save(
            self.d / "audit" / (req_id + "-request.json"),
            dict(model=model, prompt=text, media_sha256=mh, batch=bool(mapping)),
        )
        if mapping:
            save(self.d / "audit" / (req_id + "-source_ids.json"), mapping)
        try:
            # Fresh context, one HTTPS request. Provider returns raw response bytes and parsed JSON.
            result = self.invoke(model, text, media)
            raw = result["raw"]
            record.update(
                status=int(result["status"]),
                provider_id=result.get("provider_id"),
                response_sha256=sha256(raw).hexdigest(),
                usage=result.get("usage", {}),
            )
            if record["status"] != 200:
                raise RuntimeError(
                    f"{stage} 返回 HTTP {record['status']}，已停止，调用编号 {req_id}"
                )
            (self.d / "audit" / (req_id + "-response.json")).write_bytes(raw)
            value = result["json"]
            require(isinstance(value, dict), "Invalid model JSON: " + req_id)
            return value, req_id
        except RuntimeError as exc:
            # HTTP/transport failures stop new requests, even in other workers.
            with self._lock:
                self._failure = str(exc)
            raise
        finally:
            with self._lock:
                append(self.d / "calls.jsonl", record)
                self.flush()

    def attempt(self, r, scene, task, td):
        src = r["source"]
        rid = r["id"]
        lo = r["start"]
        hi = r["end"]
        require(ID.fullmatch(rid) is not None, "Bad source id")
        require(nonempty(task.get("task")), "Missing task")
        call = partial(self.call, candidate=rid)
        ff = self.ff
        paths = [td / name for name in ("full.mp4", "prefix.mp4", "use.mp4")]
        full, pre, usage = paths
        try:
            audit = fetch_clip(src, lo, hi, full, ffmpeg=ff, ffprobe=None)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
            raise Rejected("Media unavailable: " + type(e).__name__ + " " + str(e)[:160]) from None
        save(self.d / "audit" / (rid + "-av.json"), audit)
        require(not audit["near_silent"], "Near-silent clip")
        duration = min(hi - lo, audit["duration_s"], audit["audio_duration_s"])
        request = task["task"]
        basis, ca = call(
            "verify",
            dict(
                task=task,
                seconds=duration,
                index=[[round(a - lo, 2), round(b - lo, 2), k, s] for a, b, k, s in r["events"]],
            ),
            full,
            scene,
        )
        require(
            basis.get("ok") is True and basis.get("scene") == scene,
            str(basis.get("reason", "No verified gap")),
        )
        join = float(basis["join"])
        cut = float(basis["cut"])
        require(
            0 <= join < cut < duration
            and cut - join >= 1
            and (join == 0 if scene != "S1" else join > 0),
            "Invalid join/cut",
        )
        orig = basis["origin"]
        require(
            orig in ("recorded_requested", "recorded_spontaneous")
            or (scene == "S1" and orig == "authored"),
            "Feedback provenance",
        )
        if orig != "authored":
            require(cut < float(basis["available"]) <= duration, "Result already known or absent")
        require(
            all(
                isinstance(basis.get(k), str) and basis[k].strip()
                for k in ["feedback", "truth", "hidden"]
            ),
            "Missing evidence",
        )
        ev = basis["evidence"]
        require(
            all(
                e["kind"] in ("audio", "video", "both")
                and 0 <= float(e["time"]) <= duration
                and nonempty(e["fact"])
                for e in ev
            ),
            "Invalid evidence",
        )
        require(
            any(e["kind"] in ("audio", "both") for e in ev)
            and any(e["kind"] in ("video", "both") for e in ev),
            "Requires audio and visual evidence",
        )
        times = [float(e["time"]) for e in ev]
        require(
            sum(join <= t < cut for t in times) >= (2 if scene == "S4" else 1),
            "Insufficient prefix evidence",
        )
        if scene == "S4":
            require(
                len({e["fact"].strip() for e in ev if join <= float(e["time"]) < cut}) >= 2,
                "Need two distinct conflict claims",
            )
        require(
            any(t < join if scene == "S1" else t >= cut for t in times),
            "Missing hidden verification",
        )
        cutmedia(ff, full, join, cut, pre)
        blind, cb = call("prefix", {"task": request}, pre)
        require(blind["p"]["answer"] == "ASK", "Prefix model chose " + str(blind["p"]["answer"]))
        require(
            nonempty(blind["history"]) and nonempty(blind["p"]["reason"]),
            "Missing prefix rationale",
        )
        states = blind["states"]
        require(
            all(
                len(
                    {s[k].strip() for s in states if nonempty(s["state"]) and nonempty(s["output"])}
                )
                >= 2
                for k in ("state", "output")
            ),
            "No consequential competing states",
        )
        i = blind["i"]
        require(
            isinstance(i["options"], list)
            and isinstance(i["why"], list)
            and len({x.strip().casefold() for x in i["options"] if nonempty(x)})
            == len(i["options"])
            == len(i["why"])
            == 4
            and all(map(nonempty, i["why"]))
            and type(i["correct"]) is int
            and i["correct"] == 0
            and all(nonempty(i.get(k)) for k in ("target", "minimum", "test", "equivalent")),
            "Malformed MCQ",
        )
        order = list(range(4))
        random.Random(self.seed + rid).shuffle(order)
        for key in ["options", "why"]:
            i[key] = [i[key][j] for j in order]
        i["correct"] = order.index(0)
        q, ci = call("inquiry", dict(task=request, options=i["options"]), pre)
        require(
            q["action"] == "ASK" and q["valid"] == [i["correct"]] and type(q["valid"][0]) is int,
            "Not uniquely answerable or P disagreement",
        )
        # Keep the later verification footage private. A reconstructed reply is
        # supplied in text only. It must not unlock any frames beyond the prefix.
        if orig == "authored":
            use_end = cut
            shutil.copyfile(pre, usage)
        else:
            use_end = min(duration, float(basis["available"]) + 1 / 25)
            cutmedia(ff, full, join, use_end, usage)
        u, cu = call(
            "use",
            dict(
                task=request,
                question=i["options"][i["correct"]],
                asked_at=round(cut - join, 3),
                feedback=basis["feedback"],
                origin=orig,
            ),
            usage,
        )
        require(
            u["sufficient"] is True
            and nonempty(u["answer"])
            and isinstance(u["rubric"], list)
            and u["rubric"]
            and all(map(nonempty, u["rubric"]))
            and nonempty(u.get("delta")),
            "U incomplete",
        )

        def absolute(s):
            return round(lo + float(s), 4)

        item = dict(
            id=rid,
            scene=scene,
            dataset=src["dataset"],
            video=src["video"],
            task=request,
            task_origin="authored",
            start=lo,
            join=absolute(join),
            cut=absolute(cut),
            use_end=absolute(use_end),
            end=absolute(duration),
            status="review",
            truth=basis["truth"],
            history=blind["history"],
            hidden=basis["hidden"],
            feedback=basis["feedback"],
            origin=orig,
            available=absolute(basis["available"]) if orig != "authored" else None,
            evidence=[dict(e, time=absolute(e["time"])) for e in ev],
            p=blind["p"],
            states=states,
            i=i,
            u=u,
        )
        return (
            {"item": item, "independent_inquiry": q, "risks": basis.get("risks")},
            [ca, cb, ci, cu],
            paths,
        )

    def text_batch(self, stage, rows, mapping):
        """Tasks and verdicts are keyed by an opaque ID. Position is never a join key."""
        data, cid = self.call(stage, {"items": rows}, mapping=mapping)
        values = data.get("items")
        require(isinstance(values, list) and len(values) == len(mapping), f"{stage}: missing rows")
        by_id = {}
        for row in values:
            require(
                isinstance(row, dict)
                and nonempty(row.get("id"))
                and row["id"] in mapping
                and row["id"] not in by_id,
                f"{stage}: invalid or duplicate id",
            )
            by_id[row["id"]] = {k: v for k, v in row.items() if k != "id"}
        return by_id, cid

    def shortlist(self, records, batch, n):
        groups = []
        by_id = {}
        for sc in ("S4", "S3", "S2", "S1"):
            if any(i["scene"] == sc for i in self.items):
                continue
            candidates = sample(
                [
                    x
                    for x in records
                    if x["stratum"] == sc
                    and x["id"] not in self.screened
                    and (x["source"]["dataset"], x["source"]["video"]) not in self.accepted
                ],
                batch,
                self.seed + sc + str(n),
            )
            windows = []
            for x in candidates:
                key = f"c{len(by_id)}"
                by_id[key] = x
                windows.append(dict(id=key, start=x["start"], end=x["end"], events=x["events"]))
            if windows:
                groups.append({"scene": sc, "windows": windows})
        if not groups:
            return None
        mapping = {k: x["id"] for k, x in by_id.items()}
        screen, cid = self.call("screen", {"groups": groups}, mapping=mapping)
        self.screened.update(mapping.values())
        self.flush()
        picks = screen.get("picks")
        require(isinstance(picks, list), "screen: invalid picks")
        selected = defaultdict(list)
        task_inputs = []
        seen = {}
        for p in picks:
            require(
                isinstance(p, dict)
                and nonempty(p.get("id"))
                and p["id"] in by_id
                and p["id"] not in seen
                and nonempty(p.get("goal")),
                "screen: invalid pick",
            )
            k = p["id"]
            x = by_id[k]
            seen[k] = x["id"]
            src = x["source"]
            sc = x["stratum"]
            require(len(selected[sc]) < 3, "screen: more than three picks in a group")
            selected[sc].append(k)
            task_inputs.append(
                dict(
                    id=k,
                    activity=src["video"].split("-")[-1]
                    if src["dataset"] == "holo"
                    else "厨房操作",
                    opening=[e[2:] for e in x["events"] if e[1] <= x["start"] + 2],
                    goal=p["goal"],
                )
            )
        append(
            self.d / "selections.jsonl",
            dict(
                call=cid,
                picks=[
                    dict(p, source_id=seen[p["id"]], scene=by_id[p["id"]]["stratum"]) for p in picks
                ],
            ),
        )
        return selected, by_id, task_inputs, seen, cid

    def process_round(self, selection, work, workers=1):
        selected, by_id, task_inputs, seen, screen_id = selection
        if not task_inputs or self.limit - self.used < 6:
            return
        tasks, task_id = self.text_batch("task", task_inputs, seen)
        # Retain only the candidate windows awaiting the common verdict in RAM.
        with (
            TemporaryDirectory(prefix="omni_pilot_", dir=work) as tmp,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            pending = {}
            occupied = set(self.accepted)
            queue = [
                (scene, selected[scene][rank])
                for rank in range(3)
                for scene in ("S4", "S3", "S2", "S1")
                if rank < len(selected[scene])
            ]
            while queue and self.limit - self.used > len(MEDIA):
                # Reserve all four steps per candidate and one shared verdict.
                # Recompute only after every worker in this group has finished.
                slots = min(workers, (self.limit - self.used - 1) // len(MEDIA))
                jobs = {}
                busy = set()
                for scene, k in queue.copy():
                    row = by_id[k]
                    source = (row["source"]["dataset"], row["source"]["video"])
                    if scene in pending or source in occupied:
                        queue.remove((scene, k))
                        continue
                    if scene in busy:
                        continue
                    busy.add(scene)
                    if source in jobs:
                        continue  # Keep this candidate in case the other scene fails.
                    queue.remove((scene, k))
                    td = Path(tmp) / k
                    td.mkdir()
                    future = pool.submit(self.attempt, row, scene, tasks[k], td)
                    jobs[source] = scene, k, td, future
                    if len(jobs) == slots:
                        break
                for source, (scene, k, td, future) in jobs.items():
                    try:
                        entry, trace, paths = future.result()
                    except (
                        Rejected,
                        KeyError,
                        ValueError,
                        TypeError,
                        IndexError,
                        AttributeError,
                        subprocess.SubprocessError,
                    ) as exc:
                        append(
                            self.d / "rejections.jsonl",
                            dict(id=seen[k], scene=scene, reason=str(exc)[:300]),
                        )
                        shutil.rmtree(td)
                        continue
                    occupied.add(source)
                    pending[scene] = (k, entry, trace, paths)
            if not pending:
                return
            requests = [dict(id=k, **entry) for k, entry, _, _ in pending.values()]
            mapping = {k: seen[k] for k, _, _, _ in pending.values()}
            verdicts, judge_id = self.text_batch("judge", requests, mapping)
            for scene, (k, entry, trace, paths) in pending.items():
                verdict = verdicts[k]
                if not (
                    verdict.get("pass") is True
                    and nonempty(verdict.get("without_feedback"))
                    and not verdict.get("failure")
                ):
                    append(
                        self.d / "rejections.jsonl",
                        dict(
                            id=seen[k],
                            scene=scene,
                            stage="judge",
                            reason=str(verdict.get("reason", "Judge rejected"))[:300],
                        ),
                    )
                    continue
                item = entry["item"]
                item.update(calls=[screen_id, task_id, *trace, judge_id], audit=verdict)
                for key, f in zip(("media", "prefix_mp4", "usage_mp4"), paths):
                    item[key] = "media/" + item["id"] + "-" + f.name
                    shutil.copyfile(f, self.d / item[key])
                self.items.append(item)
                self.accepted.add((item["dataset"], item["video"]))
                self.flush()

    def run(self, records, rounds=1, batch=8, seed="v1", work="/dev/shm", workers=1):
        if type(workers) is not int or not 1 <= workers <= len(GAPS):
            raise ValueError("workers must be an integer between 1 and 4")
        self.seed = seed
        lut = {r["id"]: r for r in records}
        if len(lut) != len(records):
            raise ValueError("Duplicate candidate ids")
        save(
            self.d / "pool_stats.json",
            dict(
                size=len(records),
                by_hint=dict(Counter(r["stratum"] for r in records)),
                excluded_intervals={
                    r["id"]: r["excluded_intervals"] for r in records if "excluded_intervals" in r
                },
                seed=seed,
                batch=batch,
                rounds=rounds,
                limit=self.limit,
                workers=workers,
                hash=sha256(dump(records).encode()).hexdigest(),
            ),
        )
        try:
            for n in range(rounds):
                if self.used >= self.limit:
                    break
                try:
                    selection = self.shortlist(records, batch, n)
                    if selection is None:
                        break
                    self.process_round(selection, work, workers)
                except Rejected as exc:
                    append(self.d / "rejections.jsonl", dict(stage="batch", reason=str(exc)))
                    break
                if len(self.items) == len(GAPS) or self.limit - self.used < 7:
                    break
        finally:
            self.flush()
            from .render import render

            render(self.d)
        return [s for s in GAPS if not any(x["scene"] == s for x in self.items)]
