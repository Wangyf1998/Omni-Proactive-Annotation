"""Optional live diagnostic. Compare identical frames with real and silent audio."""

import re
import subprocess
import tempfile
from pathlib import Path

from ..sft.media import digest, probe
from .data import read
from .runner import Requests

SPEECH = "Transcribe the spoken English words in this clip exactly. If you hear no speech, return SILENCE. Do not describe the screen."


def check(root, out, name, svc, ffmpeg):
    source = root / "examples/HoloAssist-SFT"
    rel = "media/S2-supplement.mp4"
    clip = source / rel
    sha = digest(clip)
    if sha != read(source / "media_manifest.json")["files"][rel]["sha256"]:
        raise ValueError("audio-check fixture mismatch")
    probe(ffmpeg, clip, 3.04)
    if svc.protocol == "judge":
        raise ValueError("select a multimodal model")
    with tempfile.TemporaryDirectory() as tmp:
        muted = Path(tmp) / "control.mp4"
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-protocol_whitelist",
                "file",
                "-i",
                str(clip),
                "-map",
                "0:v:0",
                "-c:v",
                "copy",
                "-map",
                "0:a:0",
                "-af",
                "volume=0",
                "-c:a",
                "aac",
                "-map_metadata",
                "-1",
                str(muted),
            ],
            check=True,
            timeout=60,
            capture_output=True,
        )
        probe(ffmpeg, muted, 3.04)
        replies, stats = Requests(1, 2, ffmpeg).batch(
            out / name / "diagnostic.jsonl",
            svc,
            [("original", SPEECH, clip, sha), ("muted", SPEECH, muted, digest(muted))],
        )
    text = {k: v["prediction"] for k, v in replies.items()}
    passed = bool(
        re.search(r"\bregular\s+menu\b", text.get("original", ""), re.I)
        and text.get("muted", "").upper().strip(" .!") == "SILENCE"
    )
    return {
        "model": svc.route.model,
        "diagnostic_only": True,
        "passed": passed,
        "transcripts": text,
        **stats,
    }
