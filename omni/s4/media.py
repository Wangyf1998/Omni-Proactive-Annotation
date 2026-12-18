"""Physical AV separation for S4. Source seconds and composed seconds are distinct."""

import math
import shutil
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from ..sft.media import probe
from ..sft.raw.cuts import transcode
from ..sft.raw.sources import Source

FPS = 25
VOICE_LEAD_S = 0.16
CHECK_GUARD_S = 0.16


def _seconds(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("expected nonnegative, finite seconds")
    return value


def _frames(duration):
    return math.ceil(round(duration * FPS, 8))


def prefix_duration(row):
    """A partial last frame occupies one full tick, never a frame from the check."""
    span = _seconds(row["cut_s"]) - _seconds(row["start_s"])
    if round(span, 8) < 1 / FPS:
        raise ValueError("prefix must cover at least one frame")
    return _frames(span) / FPS


def _run(ffmpeg, args):
    try:
        return subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-xerror", *args],
            capture_output=True,
            check=True,
            timeout=360,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        raise ValueError("S4 media processing failed, check FFmpeg and both tracks") from None


def _input(path):
    return ["-protocol_whitelist", "file", "-threads", "2", "-i", str(path.resolve())]


def _render(ffmpeg, args, path, duration):
    # Every generated MP4 has just two streams. Remove source metadata and chapters.
    _run(
        ffmpeg,
        [
            *args,
            "-map_metadata",
            "-1",
            "-map_metadata:s",
            "-1",
            "-map_chapters",
            "-1",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "19",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(FPS),
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(path),
        ],
    )
    probe(ffmpeg, path, duration)


def prepare(row: dict, folder: Path, ffmpeg: str):
    """Physically split [start,cut) and [cut,end) on the parent recording's clock."""
    source = Path(row["file"])
    start, cut, end, offset = (_seconds(row[k]) for k in ("start_s", "cut_s", "end_s", "offset_s"))
    if not source.is_absolute() or not source.is_file() or source.suffix.lower() != ".mp4":
        raise ValueError("expected an absolute local MP4 path")
    if not offset <= start < cut < end or round(end - cut, 8) < 1 / FPS:
        raise ValueError("invalid source interval")
    if source.resolve().parent == folder.resolve() and source.resolve().name.lower() in {
        "prefix.mp4",
        "check.mp4",
        "visible.mp4",
        "session.mp4",
    }:
        raise ValueError("output would overwrite the source")
    duration = prefix_duration(row)
    span = cut - start
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        prefix = Path(temp) / "prefix.mp4"
        check = Path(temp) / "check.mp4"
        # Trim BEFORE frame-rate conversion. A post-fps -t alone can sample a later
        # source frame when a boundary falls between two 25 Hz ticks.
        _render(
            ffmpeg,
            [
                "-ss",
                f"{start - offset:.6f}",
                *_input(source),
                "-map",
                "0:V:0",
                "-map",
                "0:a:0",
                "-vf",
                f"settb=AVTB,trim=end={span:.6f},fps={FPS}:start_time=0:round=up,"
                f"scale=w='min(960,trunc(iw/2)*2)':h=-2,tpad=stop_mode=clone:stop=1,"
                f"trim=end_frame={_frames(duration)},settb=1/{FPS},setpts=N",
                "-af",
                f"atrim=end={span:.6f},apad=pad_dur=0.04,atrim=end={duration}",
            ],
            prefix,
            duration,
        )
        if _duration(ffmpeg, prefix) != duration:
            raise ValueError("incomplete S4 prefix")
        transcode(ffmpeg, Source(source, offset), (cut, end), check)
        prefix.replace(folder / prefix.name)
        check.replace(folder / check.name)


def wav_for(clip: Path, wav: Path, ffmpeg: str, start=0.0, end=None):
    """Isolate a local interval for recognition. No future audio or synthetic fallback."""
    start = _seconds(start)
    if end is not None and _seconds(end) <= start:
        raise ValueError("empty recognition interval")
    if clip.resolve() == wav.resolve():
        raise ValueError("cannot replace input with audio")
    limits = f"start={start:.6f}" + ("" if end is None else f":end={end:.6f}")
    with TemporaryDirectory(dir=wav.parent) as temp:
        part = Path(temp) / "track.wav"
        _run(
            ffmpeg,
            [
                *_input(clip),
                "-map",
                "0:a:0",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-af",
                f"atrim={limits},asetpts=PTS-STARTPTS",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(part),
            ],
        )
        with wave.open(str(part), "rb") as track:
            if not track.getnframes():
                raise ValueError("no audio in recognition interval")
        part.replace(wav)


def _duration(ffmpeg, clip):
    # Prepared clips are constant 25 fps. Count packets to avoid AAC padding/opening
    # delay and dependence on a separately installed ffprobe.
    raw = _run(ffmpeg, [*_input(clip), "-map", "0:v:0", "-c:v", "copy", "-f", "framecrc", "-"])
    frames = sum(bool(s.strip()) and not s.startswith(b"#") for s in raw.splitlines())
    if not frames:
        raise ValueError("empty video stream")
    return frames / FPS


def _sound(index, original, padded):
    # End each decoded segment at its own clock boundary before concatenation.
    n = round(original * 48000)
    m = round(padded * 48000)
    return (
        f"[{index}:a:0]aresample=48000:first_pts=0,aformat=channel_layouts=stereo,"
        f"atrim=end_sample={n},apad=whole_len={m},atrim=end_sample={m},asetpts=N/SR/TB"
    )


def _append(ffmpeg, base, other, dest, base_s, tail_s, pause_s, *, voice):
    # A constructed speech turn holds the last prefix frame, never the first check frame.
    # A separate silent guard AFTER the decision prevents AAC pre-echo on later re-cuts.
    first = round(base_s + pause_s, 6)
    total = round(first + tail_s, 6)
    pad = _frames(pause_s + (tail_s if voice else 0))
    filters = [
        _sound(0, base_s, first) + "[a0]",
        _sound(1, tail_s, tail_s) + "[a1]",
        "[a0][a1]concat=n=2:v=0:a=1[a]",
        f"[0:v:0]tpad=stop_mode=clone:stop={pad},settb=1/{FPS},setpts=N"
        + ("[v]" if voice else "[v0]"),
    ]
    if not voice:
        filters += [
            "[1:v:0]setpts=PTS-STARTPTS[v1]",
            f"[v0][v1]concat=n=2:v=1:a=0,settb=1/{FPS},setpts=N[v]",
        ]
    _render(
        ffmpeg,
        [
            *_input(base),
            *_input(other),
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-force_key_frames",
            str(first),
        ],
        dest,
        total,
    )
    if _duration(ffmpeg, dest) != total:
        raise ValueError("unexpected composition clock")
    return total


def compose(folder: Path, voice: Path | None, ffmpeg: str) -> tuple[float, float]:
    """Return (decision_s, session_end_s) in composed seconds, independent of parent time.

    Speech starts at prefix_duration(row) + VOICE_LEAD_S. Verification starts at
    decision_s + CHECK_GUARD_S. Only session.mp4 contains the verification evidence.
    """
    prefix, check = folder / "prefix.mp4", folder / "check.mp4"
    cut, tail = _duration(ffmpeg, prefix), _duration(ffmpeg, check)
    with TemporaryDirectory(dir=folder) as temp:
        visible, session = Path(temp) / "visible.mp4", Path(temp) / "session.mp4"
        if voice is None:
            shutil.copyfile(prefix, visible)
        else:
            try:
                with wave.open(str(voice), "rb") as sound:
                    raw_s = sound.getnframes() / sound.getframerate()
            except (OSError, EOFError, wave.Error, ZeroDivisionError):
                raise ValueError("invalid speech WAV") from None
            if not 0 < raw_s <= 120:
                raise ValueError("invalid speech duration")
            spoken = _frames(raw_s + VOICE_LEAD_S) / FPS
            cut = _append(ffmpeg, prefix, voice, visible, cut, spoken, VOICE_LEAD_S, voice=True)
        end = _append(ffmpeg, visible, check, session, cut, tail, CHECK_GUARD_S, voice=False)
        visible.replace(folder / visible.name)
        session.replace(folder / session.name)
    return cut, end
