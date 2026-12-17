"""Render only the approved time ranges in an episode.v2 media plan."""

import json
import math
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from ..sft.media import digest
from ..sft.raw.sources import Source


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read(path):
    return json.loads(path.read_text("utf-8-sig"), object_pairs_hook=_unique_fields)


def _seconds(value):
    if type(value) not in (float, int) or not 0 <= value < math.inf:
        raise ValueError("expected finite, nonnegative seconds")
    return value


def _binding(item, parent):
    if not isinstance(item, dict) or not isinstance(item.get("file"), str):
        raise ValueError("missing recording or file in source map")
    path = (parent / item["file"]).resolve()
    if path.suffix.lower() != ".mp4" or not path.is_file():
        raise ValueError("expected a local MP4 recording")
    offset = _seconds(item.get("offset_s", 0))
    end = _seconds(item["end_s"]) if "end_s" in item else None
    return Source(path, offset, end)


def _jobs(data, sources):
    rows = _read(data / "inputs.json")
    plan = _read(data / "private_media_plan.json")
    catalog = _read(sources)
    if not isinstance(rows, list) or not rows or not isinstance(plan, dict):
        raise ValueError("expected nonempty inputs and a media plan")
    if not isinstance(catalog, dict):
        raise ValueError("expected a source map keyed by record ID")
    if any(not isinstance(p, dict) or p.get("material") != "recording" for p in plan.values()):
        raise ValueError("only recording plans can be rendered, remove fixtures before deriving")
    jobs = {}
    recordings = {}
    for row in rows:
        name = row.get("media") if isinstance(row, dict) else None
        if not isinstance(name, str) or not re.fullmatch(r"[a-f0-9]{20}\.mp4", name):
            raise ValueError("expected a derived anonymous MP4 filename")
        stem = name[:-4]
        if name in jobs or stem not in plan:
            raise ValueError("duplicate or unplanned media in inputs")
        item = plan[stem]
        record_id = item.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError("missing recording ID")
        if record_id not in recordings:
            recordings[record_id] = _binding(catalog.get(record_id), sources.parent)
        source = recordings[record_id]
        start, end = _seconds(item.get("start_s")), _seconds(item.get("end_s"))
        if not source.offset <= start < end or (source.end is not None and source.end < end):
            raise ValueError(f"invalid recording interval for {name}")
        duration = _seconds(row.get("prompt_at_s"))
        if duration <= 0 or abs(duration - (end - start)) > 1e-6:
            raise ValueError(f"prompt time disagrees with the planned clip for {name}")
        jobs[name] = source, start, end
    if len(jobs) != len(plan):
        raise ValueError("unreferenced media in private plan")
    return jobs


def render(data: Path, sources: Path, dest: Path, ffmpeg: str) -> dict:
    """Bind private recording IDs to files. Publish only anonymous clips and their hashes."""
    if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise ValueError("choose a new or empty media output directory")
    jobs = _jobs(data, sources)
    # Keep the rest of the evaluator usable without the optional SFT dependencies.
    from ..sft.raw.cuts import transcode

    dest.mkdir(parents=True, exist_ok=True)
    hashes, unique = {}, {}
    # Finish every decode and duration check before publishing any MP4.
    with TemporaryDirectory(dir=dest) as work:
        stage = Path(work)
        for name, (src, start, end) in jobs.items():
            key = (src.file, round(start - src.offset, 6), round(end - src.offset, 6))
            target = stage / name
            if key in unique:
                original = unique[key]
                try:
                    os.link(stage / original, target)
                except OSError:
                    shutil.copyfile(stage / original, target)
                hashes[name] = hashes[original]
            else:
                # transcode seeks relative to offset_s and runs a two-track decode probe.
                transcode(ffmpeg, src, (start, end), target)
                hashes[name] = digest(target)
                unique[key] = name
        manifest = stage / "checksums.json"
        manifest.write_text(json.dumps(hashes, sort_keys=True, indent=2) + "\n", "utf-8")
        for name in hashes:
            (stage / name).rename(dest / name)
        manifest.rename(dest / manifest.name)
    return {"clips": len(jobs), "unique_intervals": len(unique), "reused": len(jobs) - len(unique)}
