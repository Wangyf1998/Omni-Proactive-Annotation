"""Actual AV cuts on the source clock, with provenance and content-verified reuse."""

import json
import math
import subprocess
from pathlib import Path
from uuid import uuid4

from ..media import Media, digest, probe
from ..schema import Candidate, ready, validate
from ..workflow import encode, fingerprint, write_atomic


def transcode(ffmpeg, src, interval, output):
    a, b = interval
    if a < src.offset or b <= a or (src.end is not None and b > src.end):
        raise ValueError("requested slice outside available original footage")
    # Accurate input seeking + decoding. Do not copy entire GOPs across a cut.
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file",
        "-ss",
        f"{a - src.offset:.6f}",
        "-threads",
        "2",
        "-i",
        str(src.file.resolve()),
        "-t",
        f"{b - a:.6f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-vf",
        "fps=25,scale=w='min(960,trunc(iw/2)*2)':h=-2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "21",
        "-preset",
        "veryfast",
        "-threads",
        "2",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(output),
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True, timeout=360)
    except (OSError, subprocess.SubprocessError) as exc:
        details = (getattr(exc, "stderr", b"") or b"").decode(errors="replace")
        cause = "missing audio track" if "0:a:0" in details else "decoder, timestamps or encoder"
        raise ValueError(f"FFmpeg failed cutting {a:g}..{b:g} ({cause})") from None
    probe(ffmpeg, output, b - a)


class Cutter(Media):
    def __init__(self, root, ffmpeg, sources):
        super().__init__(root, ffmpeg)
        self.sources = sources

    def make(self, case, names):
        principal = self.sources[case.id]
        hashes = {}
        for name in names:
            clip = case.files[name]
            src = next(
                (
                    s
                    for s in principal.earlier
                    if s.offset <= clip.range_s[0] and clip.range_s[1] <= s.end
                ),
                principal,
            )
            info = src.file.stat()
            target = (self.root / clip.file).resolve()
            if not target.is_relative_to(self.root) or target.suffix != ".mp4":
                raise ValueError("invalid generated file path")
            meta = target.with_suffix(".cut.json")
            identity = fingerprint(
                [
                    "cut-v1",
                    str(src.file.resolve()),
                    info.st_size,
                    info.st_mtime_ns,
                    src.offset,
                    case.video_id,
                    clip.range_s,
                ]
            )
            if target.is_file() and meta.is_file():
                try:
                    old = json.loads(meta.read_text("utf8"))
                    if old["key"] == identity and digest(target) == old["sha256"]:
                        hashes[name] = old["sha256"]
                        continue
                except (KeyError, ValueError, TypeError):
                    pass
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f"{uuid4().hex}.mp4")
            try:
                transcode(self.ffmpeg, src, clip.range_s, tmp)
                sha = digest(tmp)
                tmp.replace(target)
                write_atomic(
                    meta,
                    encode(
                        {
                            "key": identity,
                            "sha256": sha,
                            "range_s": clip.range_s,
                            "source": case.video_id,
                            "offset_s": src.offset,
                        }
                    ),
                )
                hashes[name] = sha
            finally:
                tmp.unlink(missing_ok=True)
        return hashes

    def verify(self, case):
        # Only evidence-model inputs are needed before the interaction has been accepted.
        return self.make(case, [n for n, clip in case.files.items() if clip in case.observations])

    def isolate(self, state):
        case = state["case"]
        action, evidence = state["interaction"], state["evidence"]
        if case.scene == "S4" and len(set(action["query_anchor_ids"])) < 2:
            raise ValueError("S4 requires two independently grounded prefix anchors")
        facts = {e["id"]: e for e in evidence["facts"]}
        visible = [facts[k] for k in action["visible_ids"]]
        hidden = [facts[k] for k in action["held_out_ids"]]
        data = case.model_dump()
        files = data["files"]
        pre = files["prefix"]["range_s"]
        # The final window must include the complete cited intervals, including point frames.
        t = case.query_s if case.query_s is not None else max(ready(f) for f in visible)
        need = max(f["time_s"][-1] + (0.04 if len(f["time_s"]) == 1 else 0) for f in visible)
        pre[1] = min(pre[1], round(pre[0] + max(1, math.ceil(max(t, need) - pre[0])), 5))
        if "full" in files:
            files["full"]["range_s"][1] = pre[1]
        if case.mode != "replay":
            extra = files["supplement"]["range_s"]
            extra[0] = max(extra[0], round(min(f["time_s"][0] for f in hidden) - 0.30, 5))
            extra[1] = min(extra[1], round(max(f["time_s"][-1] for f in hidden) + 0.35, 5))
        for name, clip in files.items():
            if clip["range_s"] != case.files[name].range_s:
                slug = fingerprint(clip["range_s"])[:12]
                clip["file"] = str(Path(clip["file"]).with_name(f"{name}-{slug}.mp4").as_posix())
        final = Candidate.model_validate(data)
        validate("interaction", action, final, evidence)
        hashes = self.make(final, final.files)
        return {"case": final, "hashes": hashes}
