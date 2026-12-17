"""Local datasets only. Index paths once. Never unpickle a user-supplied object."""

import csv
import hashlib
import json
import math
import os
import pickletools
import re
import struct
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

DATASETS = ("holoassist", "hd_epic", "captaincook4d")
HD_V1 = "4b4aebaaa5a37da4dd780e8800000a34616c10dc69a148ddf255e9e519063212"


@dataclass(frozen=True, slots=True)
class Event:
    id: str | int
    start: float
    end: float
    text: str
    kind: str = "action"
    speaker: str = ""
    error: bool = False

    def data(self):
        item = {"id": self.id, "start_s": self.start, "end_s": self.end}
        if self.kind == "speech":
            item.update(speaker=self.speaker, words=self.text)
        else:
            item.update(verb=self.text.split()[0], obj=self.text.partition(" ")[2])
            if self.kind == "sound":
                item.update(verb="sound", obj=self.text)
        if self.error:
            item["source_comment"] = "The source marks an error. Inspect the original recording."
        return item


@dataclass(frozen=True, slots=True)
class Recording:
    dataset: str
    video: str
    events: list
    duration: float | None = None


@dataclass(frozen=True, slots=True)
class Source:
    file: Path
    offset: float = 0.0
    end: float | None = None
    earlier: tuple = ()


def number(value):
    try:
        t = float(value)
        return round(t, 5) if math.isfinite(t) else -1.0
    except (TypeError, ValueError):
        return -1.0


def event(uid, start, end, text, kind="action", speaker="", error=False):
    a, b = number(start), number(end)
    text = " ".join(str(text or "").split())
    if 0 <= a < b and text and text.lower() not in ("none", "*unintelligible*"):
        return Event(uid, a, b, text, kind, speaker, error)


def ordered(events):
    result = []
    seen = set()
    for e in sorted(filter(None, events), key=lambda x: (x.start, x.end)):
        if e.id not in seen:
            seen.add(e.id)
            result.append(e)
    return result


def holo(path):
    # Keep only compact events in the index. The official JSON is a list of sessions.
    with path.open("rb") as stream:
        import ijson

        if stream.read(3) != b"\xef\xbb\xbf":
            stream.seek(0)
        for r in ijson.items(stream, "item", use_float=True):
            video = r.get("video_name")
            if not video:
                raise ValueError("HoloAssist session has no video_name")
            rows = []
            for i, e in enumerate(r.get("events", [])):
                a = e.get("attributes") or {}
                key = e.get("id", i)
                if not isinstance(key, (int, str)):
                    key = i
                stamp = (key, e.get("start"), e.get("end"))
                if e.get("label") == "Conversation":
                    purpose = str(a.get("Conversation Purpose", "")).lower()
                    who = (
                        "instructor"
                        if purpose.startswith("instructor")
                        else "operator"
                        if purpose.startswith(("student", "operator"))
                        else "unknown"
                    )
                    rows.append(
                        event(
                            *stamp,
                            a.get("Transcription"),
                            "speech",
                            who,
                            "correct the wrong" in purpose,
                        )
                    )
                elif e.get("label") == "Fine grained action":
                    obj = str(a.get("Noun") or "").replace("_", " ")
                    desc = str(a.get("Verb") or "").replace("_", " ") + " " + obj
                    rows.append(
                        event(
                            *stamp,
                            desc,
                            error="incorrect" in str(a.get("Action Correctness", "")).lower(),
                        )
                    )
            duration = number(r.get("videoMetadata", {}).get("duration", {}).get("seconds"))
            yield Recording("holoassist", video, ordered(rows), duration if duration > 0 else None)


def captain(path):
    data = json.loads(path.read_text("utf-8-sig"))
    for rec in data.values() if isinstance(data, dict) else data:
        video = str(rec["recording_id"])
        events = []
        for i, s in enumerate(rec["steps"]):
            key = f"{video}:{i}:{s.get('step_id', i)}"
            # The description is an intended step, never proof that the action succeeded.
            text = re.sub(r"^([a-z]+)-\1\b", r"\1", s.get("description", ""), flags=re.I)
            events.append(
                event(
                    key,
                    s.get("start_time"),
                    s.get("end_time"),
                    text,
                    error=s.get("has_errors") is True,
                )
            )
        yield Recording("captaincook4d", video, ordered(events))


def hd_pickle(path):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != HD_V1:
        raise ValueError(
            "Unsupported HD-EPIC pickle. Supply HD_EPIC_Narrations.csv with the official columns."
        )
    # This layout is pinned to the public narration table. Read primitive columns only.
    n = 59454
    strings, memo, mi = [], {}, 0
    for op, v, pos in pickletools.genops(blob):
        if pos >= 289 and len(strings) < 4 * n:
            if op.name in ("BINUNICODE", "SHORT_BINUNICODE"):
                strings.append(v)
                memo[mi] = v
            elif op.name in ("BINGET", "LONG_BINGET"):
                strings.append(memo[v])
        if op.name == "MEMOIZE":
            mi += 1
        if op.name == "BYTEARRAY8" and len(v) == n * 3 * 8 and len(strings) == 4 * n:
            for i in range(n):
                uid, vid, text = strings[i], strings[2 * n + i], strings[3 * n + i]
                a = struct.unpack_from("<d", v, i * 8)[0]
                b = struct.unpack_from("<d", v, (n + i) * 8)[0]
                yield vid, event(uid, a, b, text)
            return
    raise ValueError("HD-EPIC column layout mismatch")


def hd(files):
    table = defaultdict(list)
    if "hd_epic_narrations.csv" in files:
        with files["hd_epic_narrations.csv"].open(encoding="utf-8-sig", newline="") as stream:
            for i, row in enumerate(csv.DictReader(stream)):
                table[row["video_id"]].append(
                    event(
                        row.get("unique_narration_id") or f"n{i}",
                        row["start_timestamp"],
                        row["end_timestamp"],
                        row["narration"],
                    )
                )
    elif "hd_epic_narrations.pkl" in files:
        for vid, e in hd_pickle(files["hd_epic_narrations.pkl"]):
            table[vid].append(e)
    if "complete_recipes.json" in files:
        for recipe, r in json.loads(files["complete_recipes.json"].read_text("utf-8-sig")).items():
            for ci, c in enumerate(r.get("captures", [])):
                for ing, info in c.get("ingredients", {}).items():
                    for kind in ("weigh", "add"):
                        for j, e in enumerate(info.get(kind, [])):
                            table[e["video"]].append(
                                event(
                                    f"recipe:{recipe}:{ci}:{ing}:{kind}:{j}",
                                    e["start"],
                                    e["end"],
                                    kind + " " + info["name"],
                                )
                            )
    if "hd_epic_sounds.csv" in files:
        with files["hd_epic_sounds.csv"].open(encoding="utf-8-sig", newline="") as stream:
            for i, row in enumerate(csv.DictReader(stream), 2):
                table[row["video_id"]].append(
                    event(
                        f"sound:{i}",
                        int(row["start_sample"]) / 48000,
                        int(row["stop_sample"]) / 48000,
                        row["class"],
                        "sound",
                    )
                )
    for video, events in sorted(table.items()):
        yield Recording("hd_epic", video, ordered(events))


def annotation_type(path):
    name = path.name.lower()
    if name == "complete_step_annotations.json":
        return "captaincook4d"
    if name in {
        "hd_epic_narrations.pkl",
        "hd_epic_narrations.csv",
        "hd_epic_sounds.csv",
        "complete_recipes.json",
    }:
        return "hd_epic"
    if name.endswith(".json"):
        with path.open("rb") as f:
            head = f.read(131072)
        if (
            (b'"video_name"' in head or b'"videoMetadata"' in head)
            and b'"events"' in head
            and head.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"[")
        ):
            return "holoassist"
    return None


def video_key(path):
    stem = path.stem
    low = stem.lower()
    if (
        low in ("video_pitchshift", "video_compress", "video")
        and path.parent.name.lower() == "export_py"
    ):
        return path.parent.parent.name, {"video_pitchshift": 0, "video_compress": 1, "video": 2}[
            low
        ]
    if low in ("video_pitchshift", "video_compress", "video"):
        return path.parent.name, 3
    if re.fullmatch(r"\d+_\d+_(360p|4k)", low):
        if "hololens" in (p.lower() for p in path.parts):
            return None, 0
        return stem.rsplit("_", 1)[0], 0 if low.endswith("360p") else 1
    return stem, 4


class Corpus:
    def __init__(self, roots, out, selected="auto", exclude=()):
        self.ann = defaultdict(dict)
        self.media = defaultdict(list)
        self.excerpts = defaultdict(list)
        self.selected = selected
        visited = set()
        omitted = {Path(out).resolve(), *(Path(x).resolve() for x in exclude)}
        for root in map(lambda p: Path(p).resolve(), roots):
            if root in omitted or not root.is_dir():
                raise ValueError(f"Expected dataset directory distinct from output: {root}")
            for folder, dirs, files in os.walk(root):
                parent = Path(folder)
                dirs[:] = sorted(
                    d
                    for d in dirs
                    if d not in {".git", ".venv", "__pycache__"} and (parent / d) not in omitted
                )
                for name in sorted(files):
                    path = parent / name
                    if path in visited or path.suffix.lower() not in (
                        ".mp4",
                        ".json",
                        ".csv",
                        ".pkl",
                    ):
                        continue
                    visited.add(path)
                    if path.suffix.lower() == ".mp4":
                        piece = re.fullmatch(r"(.+)--(\d+(?:\.\d+)?)--(\d+(?:\.\d+)?)", path.stem)
                        if piece:
                            self.excerpts[piece[1]].append(
                                Source(path, float(piece[2]), float(piece[3]))
                            )
                        else:
                            vid, rank = video_key(path)
                            if vid:
                                self.media[vid].append((rank, path))
                        continue
                    key = annotation_type(path)
                    if not key or selected not in ("auto", key):
                        continue
                    label = name.lower() if key == "hd_epic" else "main"
                    previous = self.ann[key].get(label)
                    if previous and previous != path:
                        raise ValueError(
                            f"Multiple {key} annotations for {label}. Use non-overlapping dataset roots or select one version."
                        )
                    self.ann[key][label] = path
        if not self.ann:
            raise ValueError(
                "No supported source annotations found. See the raw dataset layout in README.md."
            )

    def recordings(self):
        for dataset in DATASETS:
            if dataset not in self.ann:
                continue
            files = self.ann[dataset]
            if dataset == "holoassist":
                yield from holo(files["main"])
            elif dataset == "captaincook4d":
                yield from captain(files["main"])
            else:
                yield from hd(files)

    def sources(self, video):
        ranked = sorted(self.media.get(video, []))
        if ranked:
            if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
                raise ValueError(
                    f"Ambiguous original MP4 for {video}. Select a single recording tree."
                )
            return [Source(ranked[0][1])]
        parts = sorted(self.excerpts.get(video, []), key=lambda s: s.offset)
        return [
            Source(s.file, s.offset, s.end, tuple(p for p in parts if p.end <= s.offset))
            for s in parts
        ]
