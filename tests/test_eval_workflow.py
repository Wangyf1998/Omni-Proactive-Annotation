"""End-to-end evaluation tests use real prefixes and stubbed or imported predictions."""

import copy
import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from omni.eval.__main__ import main
from omni.eval.data import check_row, read, validate_pairs
from omni.eval.runner import letter, lines, save

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "eval-pilot"


@unittest.skipUnless(DEMO.is_dir(), "needs packaged pilot")
class TestSuite(unittest.TestCase):
    @unittest.skipUnless(shutil.which(os.getenv("FFMPEG", "ffmpeg")), "requires FFmpeg")
    def test_audio_check_real_and_muted(self):
        import subprocess

        def stub(model, text, clip, ffmpeg):
            content = subprocess.check_output(
                [ffmpeg, "-v", "error", "-i", str(clip), "-map", "0:a:0", "-f", "s16le", "pipe:1"]
            )
            self.assertTrue(content)
            self.assertNotIn("regular menu", text)
            return "Just a regular menu." if any(content) else "SILENCE"

        with (
            patch("omni.eval.runner.generate", side_effect=stub) as fake,
            redirect_stdout(io.StringIO()),
        ):
            rc = main(
                [
                    "audio-check",
                    "--config",
                    str(ROOT / "eval.example.ini"),
                    "--model",
                    "qwen3",
                    "--out",
                    str(self.out),
                ]
            )
            self.assertEqual(fake.call_count, 2)
            self.assertEqual(rc, 0)

    def setUp(self):
        self.keys = read(DEMO / "private_keys.json")
        self.rows = {r["id"]: r for r in read(DEMO / "inputs.json")}
        self.hashes = read(DEMO / "media" / "checksums.json")
        self.pred = [
            {"id": k["id"], "prediction": k["answer"].get("letter") or k["answer"]["reference"]}
            for k in self.keys
        ]
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "run"
        self.file = self.root / "oracle.jsonl"
        save(self.file, self.pred)
        # Every test blocks network access. The public preflight below still decodes actual AV.
        net = patch("requests.Session.post", side_effect=AssertionError("no HTTP allowed"))
        net.start()
        self.addCleanup(net.stop)

    def cli(self, cmd, *args, code=0):
        err = io.StringIO()
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(err):
            rc = main([cmd, "--data", str(DEMO), *map(str, args)])
        self.assertEqual(rc, code, err.getvalue())
        return json.loads(buf.getvalue()) if buf.getvalue() else {}

    @unittest.skipUnless(shutil.which(os.getenv("FFMPEG", "ffmpeg")), "requires FFmpeg")
    def test_offline_oracle_with_real_prefixes(self):
        self.cli("check", code=2)
        doc = self.cli("score", "--split", "pilot", "--out", self.out, "--predictions", self.file)
        self.assertEqual(doc["attempts"], 0)
        self.assertEqual(doc["questions"], 19)
        scores = doc["results"]["imported"]
        for name in ("P_macro_f1", "I_accuracy", "U_accuracy", "U_counterfactual", "pair_acc"):
            self.assertEqual(scores[name], 1)
        self.assertTrue(scores["provisional"])
        p = read(self.out / "scores.json")["overall"]["P"]
        self.assertEqual(p["support"], dict(ASK=4, WAIT=2, RESPOND=1))
        self.assertEqual(p["episodes"], 5)

    @patch("omni.eval.data.probe")
    def test_multi_model_budget_and_resume(self, _probe):
        args = (
            "--split",
            "pilot",
            "--out",
            self.out,
            "--config",
            ROOT / "eval.example.ini",
            "--models",
            "qwen25",
            "minicpm",
        )

        def fake(model, text, clip, ffmpeg):
            self.assertTrue(clip.is_file())
            self.assertNotIn("episode_id", text)
            self.assertNotIn("reference", text)
            return "A"

        with patch("omni.eval.runner.generate", side_effect=fake) as stub:
            a = self.cli("run", *args, "--max-calls", 3, code=1)
            self.assertEqual(a["attempts"], 3)
            self.assertEqual(a["results"]["qwen25"]["missing_predictions"], 16)
            self.assertIsNone(a["results"]["qwen25"]["P_macro_f1"])
            b = self.cli("run", *args)
            self.assertEqual(b["attempts"], 35)
            self.assertEqual(b["results"]["minicpm"]["pending"], 8)
            self.assertEqual(self.cli("run", *args)["attempts"], 0)
            self.assertEqual(stub.call_count, 38)

    @patch("omni.eval.data.probe")
    def test_blind_grading_and_manual_review(self, _probe):
        for k, row in zip(self.keys, self.pred):
            if k["task"] == "U":
                row["prediction"] = "A paraphrase of the answer."
        save(self.file, self.pred)
        args = (
            "--split",
            "pilot",
            "--out",
            self.out,
            "--predictions",
            self.file,
            "--config",
            ROOT / "eval.example.ini",
        )
        first = self.cli("score", *args)
        self.assertIsNone(first["results"]["imported"]["pair_acc"])
        review = list(lines(self.out / "pending-review.jsonl").values())
        self.assertEqual(len(review), 8)
        review[0]["correct"] = False
        save(self.root / "checked.jsonl", review[:1])

        def fake(svc, text, clip, ffmpeg):
            self.assertIsNone(clip)
            self.assertNotIn("model", json.loads(text))
            self.assertNotIn("pair_id", text)
            return '{"verdict":"pass","reason":"Equivalent."}'

        with patch("omni.eval.runner.generate", side_effect=fake):
            b = self.cli(
                "score", *args, "--reviews", self.root / "checked.jsonl", "--judge", "judge"
            )
            self.assertEqual(b["attempts"], 7)
            self.assertEqual(b["results"]["imported"]["pair_acc"], 0.75)
            self.assertEqual(read(self.out / "scores.json")["grading"], {"judge": 7, "manual": 1})

    def test_reject_future_and_mismatched_pairs(self):
        k = next(k for k in self.keys if k["task"] == "U")
        row = self.rows[k["id"]]
        invalid = copy.deepcopy(row)
        invalid["messages"][-1]["at_s"] += 1
        with self.assertRaises(ValueError):
            check_row(invalid, k)
        validate_pairs(self.rows, self.keys, self.hashes)
        self.assertTrue(row["messages"][-1]["text"])
        row["messages"][-2]["text"] = "A different inquiry."
        with self.assertRaises(ValueError):
            validate_pairs(self.rows, self.keys, self.hashes)
        self.assertEqual(letter("A or B", "ABC"), "INVALID")
        self.assertEqual(letter("D", "ABC"), "INVALID")
        self.assertEqual(letter("b.", "ABC"), "B")
