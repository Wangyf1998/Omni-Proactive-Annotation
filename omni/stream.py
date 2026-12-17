"""Read selected intervals into small H.264/AAC clips. No upstream files on disk.

Needs requests and an FFmpeg binary with x264/AAC. Pass ffprobe=None to
verify by full clip decode alone. Input times are seconds on the source clock.
"""

import hashlib
import json
import math
import os
import re
import secrets
import subprocess
import tarfile
import tempfile
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urljoin, urlsplit

TAR = "https://hl2data.z5.web.core.windows.net/holoassist-data-release/video_pitch_shifted.tar"
MIRROR = (
    "https://hf-mirror.com/datasets/SitongGong/HoloAssist/resolve/main/video_pitch_shifted_part_a"
)
PART = 42949672960
CHUNK = 1024 * 1024
MAX_BYTES = 96 * CHUNK
TIMEOUT = 200


def _check_url(dataset, url):
    u = urlsplit(url)
    if u.scheme != "https" or u.port not in (443, None) or u.username is not None:
        raise ValueError("Invalid source URL")
    repo = {"hd_epic": "WitneyWW/HD-EPIC", "captaincook": "qwdaxc/CaptainCook4D"}[dataset]
    if u.hostname in ("hf-mirror.com", "huggingface.co"):
        if u.path.startswith("/datasets/" + repo + "/resolve/main/") and u.path.lower().endswith(
            ".mp4"
        ):
            return
    elif dataset == "hd_epic" and u.hostname == "data.bris.ac.uk":
        if u.path.startswith(
            "/datasets/3cqb5b81wk2dc2379fx1mrxh47/Videos/"
        ) and u.path.lower().endswith(".mp4"):
            return
    elif dataset == "captaincook" and u.hostname in ("utdallas.box.com", "utdallas.app.box.com"):
        return
    raise ValueError("Unsupported source")


class _Budget:
    def __init__(self):
        self.deadline = time.monotonic() + TIMEOUT
        self.used = self.received = self.calls = 0
        self.sizes = {}
        self.lock = threading.Lock()

    def remaining(self):
        t = self.deadline - time.monotonic()
        if t <= 0:
            raise TimeoutError("Clip time budget exhausted")
        return t

    def read(self, url, first, count):
        import requests

        target = url
        for _ in range(6):
            with self.lock:
                if self.used + count > MAX_BYTES or self.calls >= 200:
                    raise RuntimeError("HTTP range budget exhausted")
                self.used += count
                self.calls += 1
            last = first + count - 1
            headers = {"Range": "bytes=%d-%d" % (first, last), "Accept-Encoding": "identity"}
            try:
                with requests.get(
                    target,
                    stream=True,
                    headers=headers,
                    allow_redirects=False,
                    timeout=min(14, self.remaining()),
                ) as response:
                    if response.is_redirect:
                        target = urljoin(target, response.headers["Location"])
                        dest = urlsplit(target)
                        if (
                            dest.scheme != "https"
                            or dest.port not in (443, None)
                            or dest.username is not None
                            or not (dest.hostname or "").endswith(
                                (
                                    ".hf.co",
                                    ".huggingface.co",
                                    ".hf-mirror.com",
                                    ".box.com",
                                    ".boxcloud.com",
                                    ".bris.ac.uk",
                                )
                            )
                            and dest.hostname not in ("huggingface.co", "hf-mirror.com")
                        ):
                            raise ValueError("Unsupported redirect host")
                        # A redirect does not consume the requested media payload.
                        with self.lock:
                            self.used -= count
                        continue
                    match = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
                    )
                    if response.status_code != 206 or not match:
                        raise ValueError("Invalid range response (HTTP %d)" % response.status_code)
                    lo, hi, size = map(int, match.groups())
                    if (
                        (lo, hi) != (first, last)
                        or size <= last
                        or self.sizes.setdefault(url, size) != size
                    ):
                        raise ValueError("Inconsistent Content-Range")
                    body = response.raw.read(count)
                    with self.lock:
                        self.received += len(body)
                    if len(body) != count:
                        raise IOError("Truncated HTTP range")
                    return body, size
            except requests.RequestException as e:
                raise IOError("Range request failed: " + type(e).__name__) from None
        raise ValueError("Too many redirects")


def _source(source, budget, mirror=False):
    dataset = source["dataset"]
    if dataset != "holo":
        url = source["url"]
        if dataset == "hd_epic" and mirror:
            vid = source["video"]
            if not re.fullmatch(r"P0[1-9]-[0-9]{8}-[0-9]{6}", vid):
                raise ValueError("Invalid HD-EPIC source ID")
            url = (
                "https://hf-mirror.com/datasets/WitneyWW/HD-EPIC/resolve/main/video/"
                + vid[:3]
                + "/"
                + vid
                + ".mp4"
            )
        _check_url(dataset, url)
        _, size = budget.read(url, 0, 1)

        def read(i, n):
            return budget.read(url, i, n)[0]

        return read, size, url.split("?")[0]
    offset, size = int(source["offset"]), int(source["bytes"])
    if offset < 512 or offset % 512 or size <= 0:
        raise ValueError("Invalid TAR member offset or length")

    def read(i, n):
        pos = offset + i
        if not mirror:
            return budget.read(TAR, pos, n)[0]
        pieces = []
        while n:
            index, local = divmod(pos, PART)
            if not 0 <= index < 5:
                raise ValueError("Missing HF part")
            take = min(n, PART - local)
            pieces.append(budget.read(MIRROR + "abcde"[index], local, take)[0])
            n -= take
            pos += take
        return b"".join(pieces)

    item = tarfile.TarInfo.frombuf(read(-512, 512), "utf-8", "strict")
    if (
        not item.isfile()
        or item.size != size
        or item.name.lstrip("./") != source["video"] + "/Export_py/Video_pitchshift.mp4"
    ):
        raise ValueError("TAR member does not match video ID and byte count")
    return read, size, (MIRROR + "[a-e]" if mirror else TAR) + "#" + item.name


def _trim(read, size, start, duration, dest, ffmpeg, budget):
    path = "/" + secrets.token_hex(16) + ".mp4"
    cache, lock, closing, errors = OrderedDict(), threading.Lock(), threading.Event(), []

    def get(pos):
        base = pos // CHUNK * CHUNK
        with lock:
            if closing.is_set():
                raise ConnectionAbortedError()
            if base not in cache:
                cache[base] = read(base, min(CHUNK, size - base))
                if len(cache) > 6:
                    cache.popitem(last=False)
            cache.move_to_end(base)
            return memoryview(cache[base])[pos - base :]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.serve(True)

        def do_HEAD(self):
            self.serve(False)

        def serve(self, send):
            if self.path != path:
                return self.send_error(404)
            entry = self.headers.get("Range", "")
            mat = re.fullmatch(r"bytes=(\d+)-(\d*)", entry)
            if entry and not mat:
                return self.send_error(416)
            pos = int(mat[1]) if mat else 0
            end = min(size, int(mat[2]) + 1) if mat and mat[2] else size
            if pos >= end:
                return self.send_error(416)
            self.send_response(206 if mat else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - pos))
            if mat:
                self.send_header("Content-Range", "bytes %d-%d/%d" % (pos, end - 1, size))
            self.end_headers()
            try:
                while send and pos < end and not closing.is_set():
                    payload = get(pos)[: end - pos]
                    self.wfile.write(payload)
                    pos += len(payload)
            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                pass  # Normal FFmpeg seek.
            except Exception as e:
                errors.append(str(e)[:130])
            finally:
                self.close_connection = True

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.daemon_threads = False
        t = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        t.start()
        try:
            src = "http://127.0.0.1:%d%s" % (server.server_port, path)
            env = {
                **os.environ,
                "no_proxy": "127.0.0.1,localhost",
                "NO_PROXY": "127.0.0.1,localhost",
            }
            result = subprocess.run(
                [
                    str(ffmpeg),
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-xerror",
                    "-y",
                    "-threads",
                    "3",
                    "-ss",
                    "%.6f" % start,
                    "-i",
                    src,
                    "-t",
                    "%.6f" % duration,
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-map_metadata",
                    "-1",
                    "-map_chapters",
                    "-1",
                    "-vf",
                    "scale='trunc(min(iw,960)/2)*2':-2,fps=25",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    "3",
                    "-crf",
                    "20",
                    "-preset",
                    "veryfast",
                    "-c:a",
                    "aac",
                    "-ar",
                    "48000",
                    "-ac",
                    "1",
                    "-b:a",
                    "112k",
                    "-movflags",
                    "+faststart",
                    str(dest),
                ],
                capture_output=True,
                timeout=budget.remaining(),
                env=env,
            )
            if result.returncode:
                msg = result.stderr.decode("utf-8", "replace").replace(src, "source")
                raise RuntimeError(errors[0] if errors else msg[-320:])
        finally:
            closing.set()
            server.shutdown()
            t.join()


def _verify(temp, ffmpeg, ffprobe, duration, budget):
    if ffprobe:
        p = subprocess.run(
            [
                str(ffprobe),
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name,start_time,duration",
                "-of",
                "json",
                str(temp),
            ],
            check=True,
            capture_output=True,
            timeout=budget.remaining(),
        )
        streams = json.loads(p.stdout)["streams"]
        if {s["codec_name"] for s in streams} != {"h264", "aac"} or any(
            abs(float(s["start_time"])) > 0.10 or abs(float(s["duration"]) - duration) > 0.13
            for s in streams
        ):
            raise ValueError("Unexpected audio/video streams or clocks")
    p = subprocess.run(
        [
            str(ffmpeg),
            "-nostdin",
            "-hide_banner",
            "-xerror",
            "-threads",
            "3",
            "-i",
            str(temp),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-af",
            "volumedetect",
            "-progress",
            "pipe:1",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        timeout=budget.remaining(),
    )
    log = p.stderr.decode("utf-8", "replace")
    frames = re.findall(rb"(?m)^frame=\s*(\d+)", p.stdout)
    samples = re.findall(r"n_samples:\s*(\d+)", log)
    peaks = re.findall(r"max_volume:\s*(-?[\d.]+) dB", log)
    if p.returncode or not frames or not samples or not peaks:
        raise ValueError("Could not verify decoded video and audio")
    nv, na, peak = int(frames[-1]), int(samples[-1]), float(peaks[-1])
    if abs(nv / 25 - duration) > 0.12 or abs(na / 48000 - duration) > 0.12:
        raise ValueError("Truncated or misaligned clip")
    return dict(
        video_frames=nv,
        audio_samples=na,
        peak_dbfs=peak,
        near_silent=peak < -50,
        duration_s=nv / 25,
        audio_duration_s=round(na / 48000, 5),
        video_codec="h264",
        audio_codec="aac",
        audio_hz=48000,
        fps=25,
    )


def fetch_clip(source, start, end, out, ffmpeg="ffmpeg", ffprobe="ffprobe"):
    """Write only a validated excerpt. HoloAssist tries the official TAR, HD-EPIC prefers HF."""
    start, end = float(start), float(end)
    if not (0 <= start < end and math.isfinite(end) and end - start <= 180):
        raise ValueError("Expected a positive interval of up to 180 seconds")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    budget = _Budget()
    attempts = []
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="range-") as tmp:
        temp = Path(tmp) / "part.mp4"
        routes = {"holo": [False, True], "hd_epic": [True, False]}.get(source["dataset"], [False])
        for mirror in routes:
            try:
                read, size, ref = _source(source, budget, mirror)
                _trim(read, size, start, end - start, temp, ffmpeg, budget)
                break
            except (ValueError, RuntimeError, OSError, tarfile.TarError) as e:
                attempts.append(str(e)[:160])
        else:
            raise RuntimeError(" | ".join(attempts))
        audit = _verify(temp, ffmpeg, ffprobe, end - start, budget)
        h = hashlib.sha256()
        with temp.open("rb") as f:
            for block in iter(lambda: f.read(CHUNK), b""):
                h.update(block)
        audit.update(
            dataset=source["dataset"],
            video=source.get("video"),
            source=ref,
            start_s=start,
            end_s=end,
            source_bytes=size,
            http_requests=budget.calls,
            range_bytes=budget.received,
            range_budget=MAX_BYTES,
            clip_bytes=temp.stat().st_size,
            sha256=h.hexdigest(),
            elapsed_s=round(time.monotonic() - begin, 3),
            previous_attempts=attempts,
        )
        temp.replace(out)
        return audit
