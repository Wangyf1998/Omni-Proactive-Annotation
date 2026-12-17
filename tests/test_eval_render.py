"""Media binding and physical prefix isolation. No model endpoints are used."""

import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from omni.eval.render import render
from omni.sft.media import digest, probe

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "examples/HoloAssist-SFT/media/S1-prefix.mp4"
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
HAS_TOOLS = (
    shutil.which(FFMPEG)
    and CLIP.is_file()
    and importlib.util.find_spec("langgraph")
    and importlib.util.find_spec("langsmith")
)


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


class RenderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.dest = self.data / "public"
        self.sources = self.data / "sources.json"
        self.video = self.data / "source.mp4"
        self.video.touch()
        write(self.sources, {"R1": {"file": "source.mp4", "offset_s": 30}})
        self.plan = {}
        self.inputs = []
        for number, duration in enumerate((0.8, 0.8, 1.6)):
            stem = f"{number:020x}"
            self.plan[stem] = dict(
                record_id="R1", start_s=31, end_s=31 + duration, material="recording"
            )
            self.inputs.append({"id": str(number), "media": stem + ".mp4", "prompt_at_s": duration})

    def run_plan(self):
        write(self.data / "inputs.json", self.inputs)
        write(self.data / "private_media_plan.json", self.plan)
        return render(self.data, self.sources, self.dest, FFMPEG)

    def test_reject_invalid_intervals_and_nonrecordings(self):
        stem = self.inputs[-1]["media"][:-4]
        original = self.plan[stem]
        for changes in (
            {"start_s": 29},
            {"start_s": 33},
            {"start_s": float("nan")},
            {"end_s": float("inf")},
            {"end_s": True},
            {"end_s": 32.9},
            {"record_id": "unknown"},
            {"material": "fixture"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.plan[stem] = {**original, **changes}
                self.run_plan()
        self.assertFalse(self.dest.exists())

    def test_private_plan_and_public_names_must_match(self):
        for bad in ("../target.mp4", self.inputs[0]["media"], "f" * 20 + ".mp4"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.inputs[-1]["media"] = bad
                self.run_plan()
        self.inputs.pop()
        with self.assertRaisesRegex(ValueError, "unreferenced"):
            self.run_plan()
        self.assertFalse(self.dest.exists())

    def test_reject_existing_material_and_duplicate_bindings(self):
        self.sources.write_text('{"R1": {}, "R1": {}}', "utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            self.run_plan()
        self.dest.mkdir()
        write(self.dest / "existing.json", {"keep": True})
        with self.assertRaisesRegex(ValueError, "empty"):
            self.run_plan()
        self.assertTrue((self.dest / "existing.json").exists())

    @unittest.skipUnless(HAS_TOOLS, "requires the real example clip, FFmpeg and SFT extras")
    def test_real_offsets_hashes_and_deduplication(self):
        from omni.sft.raw.cuts import transcode

        shutil.copyfile(CLIP, self.video)
        before = digest(self.video)
        with patch("omni.sft.raw.cuts.transcode", wraps=transcode) as cut:
            counts = self.run_plan()
            self.assertEqual(cut.call_count, 2)
        self.assertEqual(counts, {"clips": 3, "unique_intervals": 2, "reused": 1})
        hashes = json.loads((self.dest / "checksums.json").read_text("utf-8"))
        names = [row["media"] for row in self.inputs]
        self.assertEqual({p.name for p in self.dest.iterdir()}, set(names) | {"checksums.json"})
        self.assertEqual(hashes, {name: digest(self.dest / name) for name in names})
        self.assertEqual(hashes[names[0]], hashes[names[1]])
        self.assertNotEqual(hashes[names[1]], hashes[names[2]])
        probe(FFMPEG, self.dest / names[0], 0.8)
        probe(FFMPEG, self.dest / names[2], 1.6)
        self.assertEqual(before, digest(self.video))

    @unittest.skipUnless(HAS_TOOLS, "requires the real example clip, FFmpeg and SFT extras")
    def test_too_short_source_publishes_nothing(self):
        write(self.sources, {"R1": {"file": str(CLIP), "offset_s": 30}})
        self.plan[self.inputs[-1]["media"][:-4]]["end_s"] = 131
        self.inputs[-1]["prompt_at_s"] = 100
        with self.assertRaisesRegex(ValueError, "duration|FFmpeg"):
            self.run_plan()
        self.assertFalse(self.dest.exists() and any(self.dest.iterdir()))
