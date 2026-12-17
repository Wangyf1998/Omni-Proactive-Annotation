"""Check pre-cut inputs. Only verified bytes under the media root can be uploaded."""

import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as inp:
        for chunk in iter(lambda: inp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(ffmpeg, path, duration):
    # Stream and time base are fixed by -map. Scale down the decoded frames before hashing.
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file",
        "-threads",
        "2",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        "-vf",
        "scale=2:2",
        "-ar",
        "8000",
        "-ac",
        "1",
        "-f",
        "framecrc",
        "-",
    ]
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True, timeout=180).stdout
        tb, end = {}, [0.0, 0.0]
        for line in raw.decode("ascii").splitlines():
            if line.startswith("#tb "):
                stream, unit = line[4:].split(":")
                tb[int(stream)] = Fraction(unit.strip())
            elif line and not line.startswith("#"):
                i, _, pts, size = map(int, line.split(",")[:4])
                end[i] = max(end[i], float(tb[i] * (pts + size)))
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError):
        raise ValueError("cannot decode both tracks, check FFmpeg and input MP4") from None
    if any(t <= 0 or abs(t - duration) > 0.10 for t in end):
        raise ValueError("audio/video duration disagrees with declared range")


class Media:
    def __init__(self, root, ffmpeg):
        self.root, self.ffmpeg = Path(root).resolve(), ffmpeg
        manifest = self.root / "media_manifest.json"
        self.index = json.loads(manifest.read_text("utf-8"))["files"] if manifest.exists() else None

    def path(self, clip):
        path = (self.root / clip.file).resolve()
        if (
            Path(clip.file).is_absolute()
            or not path.is_relative_to(self.root)
            or path.suffix.lower() != ".mp4"
            or not path.is_file()
        ):
            raise ValueError("expected a relative MP4 under media-root")
        return path

    def verify(self, case):
        hashes = {}
        for name, clip in case.files.items():
            path = self.path(clip)
            sha = digest(path)
            if self.index is not None:
                item = self.index.get(clip.file, {})
                if not (
                    item.get("sha256") == sha
                    and item.get("source") == case.video_id
                    and item.get("original_range_s") == clip.range_s
                    and item.get("decoded_contiguous")
                    and item.get("video", {}).get("frames", 0) > 0
                    and item.get("audio", {}).get("channels", 0) > 0
                    and item.get("audio", {}).get("decoded_samples", 0) > 0
                ):
                    raise ValueError("media does not match the supplied media_manifest.json")
            else:
                probe(self.ffmpeg, path, clip.range_s[1] - clip.range_s[0])
            if any(sha == h and case.files[k].range_s != clip.range_s for k, h in hashes.items()):
                raise ValueError("same bytes used for different source intervals")
            hashes[name] = sha
        return hashes
