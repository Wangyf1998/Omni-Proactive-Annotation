"""Build media and verify A/V boundaries for the four local HoloAssist examples.

Usage: python prepare_media.py --source ../HoloAssist-4x3 --ffmpeg ffmpeg
Paths default to the sibling demo directory and ffmpeg on PATH.
Requires Python 3.10+ and FFmpeg with libx264 and AAC.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "media"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args):
    return subprocess.run([FF, "-hide_banner", "-nostdin", "-xerror", *args],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=True)


def probe(p, duration):
    # Decode both streams completely. Using decoded PCM includes codec padding.
    res = run("-i", p, "-map", "0:v:0", "-map", "0:a:0", "-c:v", "rawvideo",
              "-c:a", "pcm_s16le", "-f", "framecrc", "-")
    meta = res.stderr.split("Stream mapping:")[0]
    streams = [s for s in meta.splitlines() if "Stream #0:" in s]
    assert len(streams) == 2 and "Video: h264" in streams[0] and "Audio: aac" in streams[1]
    assert "25 fps" in streams[0] and "48000 Hz, mono" in streams[1]
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", meta).groups()
    seconds = round(3600 * int(h) + 60 * int(m) + float(s), 3)
    assert abs(seconds - duration) <= 0.011, (p, seconds, duration)
    assert "#tb 0: 1/25" in res.stdout and "#tb 1: 1/48000" in res.stdout
    assert "#dimensions 0: 800x450" in res.stdout
    positions = [0, 0]
    for line in res.stdout.splitlines():
        if line.startswith("#"):
            continue
        track, _, pts, units = map(int, line.split(",")[:4])
        assert pts == positions[track], (p, line, positions)
        positions[track] += units
    frames, samples = positions
    assert frames == round(duration * 25), (p, frames, duration)
    padding = samples - round(duration * 48000)
    assert abs(padding) < 1024, (p, padding)
    return {"duration_s": seconds, "video": {"codec": "h264", "size": "800x450", "fps": 25,
            "frames": frames}, "audio": {"codec": "aac", "rate": 48000,
            "channels": 1, "decoded_samples": samples, "tail_padding_samples": padding},
            "decoded_contiguous": True}


def build(source):
    OUT.mkdir(parents=True, exist_ok=True)
    assert OUT.resolve() != (source / "media").resolve()
    ann = json.loads((source / "annotations.json").read_text(encoding="utf-8-sig"))
    old = json.loads((source / "media-check.json").read_text(encoding="utf-8-sig"))
    entries = {}
    by_path = {m["file"]: m for item in ann["items"] for m in item["media"].values()}
    assert set(by_path) == set(old) and len(by_path) == 12
    for name, m in by_path.items():
        src, dst = source / name, HERE / name
        assert sha(src) == m["sha256"] == old[name]["sha256"]
        shutil.copyfile(src, dst)
        assert sha(dst) == m["sha256"]
        entries[name] = {"sha256": sha(dst), "source": m["source"],
                         "original_range_s": [m["start"], m["end"]],
                         "verified_against": ["annotations.json", "media-check.json"]}
    for src in sorted((source / "media").glob("*.jpg")):
        dst = OUT / src.name
        shutil.copyfile(src, dst)
        assert sha(dst) == sha(src)
        entries["media/" + src.name] = {"sha256": sha(dst), "verified_against": ["source_jpg_bytes"]}

    # The existing context starts at 100.80 s. Trim both tracks before encoding.
    # [103.20,143.28) is [2.40,42.48) locally, i.e. frames [60,1062).
    name = "media/S1-full.mp4"
    context = "media/S1-context.mp4"
    assert entries[context]["original_range_s"] == [100.8, 147.2]
    run("-v", "error", "-y", "-i", HERE / context, "-map", "0:v:0", "-map", "0:a:0",
        "-vf", "fps=25,trim=start_frame=60:end_frame=1062,setpts=N/(25*TB)",
        "-fps_mode", "cfr", "-r", "25",
        "-af", "atrim=start_sample=115200:end_sample=2039040,asetpts=PTS-STARTPTS",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-ar", "48000",
        "-movflags", "+faststart", HERE / name)
    entries[name] = {"sha256": sha(HERE / name), "source": entries[context]["source"],
                     "original_range_s": [103.2, 143.28], "derived_from": context,
                     "parent_range_s": [2.4, 42.48], "parent_range_frames": [60, 1062],
                     "parent_range_audio_samples": [115200, 2039040]}
    for path, record in entries.items():
        if not path.endswith(".mp4"):
            continue
        a, b = record["original_range_s"]
        record.update(probe(HERE / path, round(b - a, 3)))
        if path in old:
            assert record["video"]["frames"] == old[path]["frames"]
        print(path, record["video"]["frames"], record["audio"]["decoded_samples"])
    manifest = {"intervals": "[start,end)", "source": ann["dataset"],
                "release": ann["release"], "license": ann["license"],
                "ffmpeg_version": run("-version").stdout.splitlines()[0],
                "note": "母片时间沿用原试标。AAC 末尾的编码填充不属于恢复证据。原试标仅登记 MP4 哈希，JPG 按源文件逐字节核对。",
                "files": entries}
    (HERE / "media_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)
                                             + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--source", type=Path, default=HERE.parent / "HoloAssist-4x3")
    args = parser.parse_args()
    FF = args.ffmpeg
    build(args.source.resolve())
