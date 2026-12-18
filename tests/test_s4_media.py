"""Check the decoded material exposed to S4 observers, using no model services."""

import math
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from omni.s4.media import (
    CHECK_GUARD_S,
    FPS,
    VOICE_LEAD_S,
    compose,
    prefix_duration,
    prepare,
    wav_for,
)
from omni.sft.raw.cuts import transcode
from omni.sft.raw.sources import Source

FF = os.environ.get("FFMPEG", "ffmpeg")
DEMO = Path(__file__).resolve().parents[1] / "examples/HoloAssist-SFT/media/S1-context.mp4"


def ff(*args):
    return subprocess.run(
        [FF, "-nostdin", "-v", "error", *args],
        check=True,
        capture_output=True,
        timeout=30,
    ).stdout


class S4MediaValidation(unittest.TestCase):
    def test_invalid_times_fail_before_decode(self):
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run") as run:
            src = Path(tmp) / "recording.mp4"
            src.touch()
            row = {"file": str(src), "start_s": 20, "cut_s": 22, "end_s": 23, "offset_s": 20}
            for bad in [
                {"cut_s": 23},
                {"cut_s": 20},
                {"cut_s": 20.001},
                {"offset_s": 21},
                {"end_s": float("inf")},
                {"start_s": True},
                {"cut_s": float("nan")},
                {"file": "https://example.invalid/recording.mp4"},
            ]:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    prepare({**row, **bad}, Path(tmp), FF)
            with self.assertRaises(ValueError):
                wav_for(src, src.with_suffix(".wav"), FF, 1, 0)
            with self.assertRaises(ValueError):
                wav_for(src, src, FF)
            run.assert_not_called()


@unittest.skipUnless(shutil.which(FF), "requires FFmpeg")
class S4Media(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "raw.mp4"
        self.out = self.root / "case"

    def sample(self):
        # Red + silence before the cut, blue + tone after. Lossless input audio lets
        # the test attribute any pre-echo to our processing, not source compression.
        ff(
            "-f",
            "lavfi",
            "-i",
            "color=red:size=128x96:rate=50:duration=1[r];"
            "color=blue:size=128x96:rate=50:duration=1[b];[r][b]concat=n=2:v=1:a=0",
            "-f",
            "lavfi",
            "-i",
            r"aevalsrc=if(lt(t\,1)\,0\,sin(2000*2*PI*t)*0.4):s=48000:d=2",
            "-metadata",
            "title=private-source-label",
            "-c:v",
            "libx264",
            "-c:a",
            "alac",
            str(self.source),
        )
        row = {
            "file": str(self.source),
            "offset_s": 10,
            "start_s": 10.2,
            "cut_s": 11,
            "end_s": 12,
        }
        prepare(row, self.out, FF)
        return row

    def audio(self, name, start=0, end=None):
        path = self.root / "audio.wav"
        wav_for(self.out / name, path, FF, start, end)
        with wave.open(str(path)) as stream:
            self.assertEqual(stream.getparams()[:3], (1, 2, 16000))
            return memoryview(stream.readframes(stream.getnframes())).cast("h")

    def colors(self, name):
        path = self.out / name
        self.assertNotIn(b"private-source-label", path.read_bytes())
        raw = ff(
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            "scale=2:2",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        )
        return "".join("r" if r > b else "b" for r, b in zip(raw[::12], raw[2::12]))

    def check_boundaries(self, cut, end):
        check_start = round(cut + CHECK_GUARD_S, 6)
        self.assertEqual(end, round(check_start + 1, 6))
        self.assertEqual(self.colors("visible.mp4"), "r" * round(cut * FPS))
        self.assertEqual(self.colors("session.mp4"), "r" * round(check_start * FPS) + "b" * FPS)
        self.assertGreater(max(self.audio("session.mp4", check_start, end)), 1000)
        # Recreate the actual P/I crop used by omni.eval.render.
        transcode(FF, Source(self.out / "session.mp4"), (0, cut), self.out / "observer.mp4")
        self.assertEqual(self.colors("observer.mp4"), "r" * round(cut * FPS))
        self.assertLess(max(map(abs, self.audio("observer.mp4", cut - 0.08, cut))), 10)

    def test_text_branch_preserves_original_and_hides_both_future_tracks(self):
        row = self.sample()
        cut, end = compose(self.out, None, FF)
        self.assertEqual(cut, prefix_duration(row))
        self.assertEqual(cut, 0.8)
        self.assertEqual(
            (self.out / "prefix.mp4").read_bytes(), (self.out / "visible.mp4").read_bytes()
        )
        self.assertEqual(max(map(abs, self.audio("visible.mp4"))), 0)
        self.check_boundaries(cut, end)

    def test_speech_is_a_separate_recoverable_turn(self):
        row = self.sample()
        voice = self.root / "speech.wav"
        with wave.open(str(voice), "wb") as stream:
            stream.setparams((1, 2, 24000, 0, "NONE", ""))
            stream.writeframes(
                b"".join(
                    struct.pack("<h", round(12000 * math.sin(2 * math.pi * 400 * n / 24000)))
                    for n in range(12000)
                )
            )
        cut, end = compose(self.out, voice, FF)
        self.assertEqual(cut, 1.64)
        start = prefix_duration(row)
        readback = self.audio("visible.mp4", start, cut)
        self.assertEqual(len(readback), round((cut - start) * 16000))
        self.assertEqual(max(map(abs, readback[: round((VOICE_LEAD_S - 0.04) * 16000)])), 0)
        self.assertGreater(max(readback), 1000)
        self.assertEqual(max(map(abs, readback[-1600:])), 0)
        self.assertEqual(max(map(abs, self.audio("visible.mp4", end=start))), 0)
        self.check_boundaries(cut, end)

    def test_missing_audio_fails_without_creating_a_silent_replacement(self):
        ff(
            "-f",
            "lavfi",
            "-i",
            "color=red:size=32x32:rate=25:duration=2",
            "-an",
            "-c:v",
            "libx264",
            str(self.source),
        )
        row = dict(file=str(self.source), offset_s=0, start_s=0, cut_s=1, end_s=2)
        with self.assertRaises(ValueError):
            prepare(row, self.out, FF)
        self.assertFalse((self.out / "prefix.mp4").exists())

    @unittest.skipUnless(DEMO.is_file(), "needs HoloAssist clip")
    def test_fractional_source_clock_real_recording(self):
        row = dict(file=str(DEMO), offset_s=100.8, start_s=101.4, cut_s=104.095, end_s=106.10)
        prepare(row, self.out, FF)
        cut, end = compose(self.out, None, FF)
        self.assertEqual(cut, 2.72)
        self.assertLessEqual(abs((end - cut - CHECK_GUARD_S) - 2.005), 1 / FPS)
        self.assertGreater(max(map(abs, self.audio("visible.mp4"))), 0)
        self.assertGreater(max(map(abs, self.audio("session.mp4", cut + CHECK_GUARD_S))), 0)
        with self.assertRaises(ValueError):
            self.audio("visible.mp4", end + 1)
        voice = self.root / "invalid.wav"
        voice.write_bytes(b"not an audio file")
        with self.assertRaises(ValueError):
            compose(self.out, voice, FF)
