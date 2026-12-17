"""Portable handoff tests. No transport may leave the test process."""

import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HAS_DEPS = all(importlib.util.find_spec(x) for x in ("langgraph", "langdetect"))
if HAS_DEPS:
    from omni.sft.__main__ import default_demo, from_demo, main
    from omni.sft.gateway import load_config
    from omni.sft.language import check_candidate, check_result

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "sft.example.ini"


@unittest.skipUnless(HAS_DEPS, "install requirements-sft.txt")
class Handoff(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        env = {k: v for k, v in os.environ.items() if not k.startswith("SFT_")}
        ctx = patch.dict(os.environ, env, clear=True)
        ctx.start()
        self.addCleanup(ctx.stop)
        if not (default_demo() / "records/S1.json").exists():
            self.skipTest("starter media not included in this checkout")

    def cli(self, cmd, *args):
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            rc = main([cmd, "--out", str(self.out), *args])
            self.assertEqual(rc, 0)
            return json.loads(stdout.getvalue().strip().splitlines()[-1])

    def test_cli_language_isolation(self):
        with patch("requests.Session.post", side_effect=AssertionError("offline")) as post:
            info = self.cli("replay")
            zh = self.cli("replay", "--language", "zh")
            self.cli("prepare", "--with-evidence")
            post.assert_not_called()
        self.assertEqual(info["instances"], 12)
        self.assertEqual(info["review_instances"], 4)
        self.assertEqual(zh["status"], info["status"])
        for name in (
            "scripts.jsonl",
            "review.jsonl",
            "audit.jsonl",
            "instances.jsonl",
            "timeline.html",
        ):
            target = (self.out / "replay" / name).read_text("utf-8")
            self.assertIsNone(re.search(r"[\u4e00-\u9fff]", target))
            self.assertNotIn("@@", target)
            self.assertRegex((self.out / "zh/replay" / name).read_text("utf-8"), r"[\u4e00-\u9fff]")
        self.assertNotIn("final_answer", (self.out / "with_evidence.jsonl").read_text("utf-8"))

    def test_language_and_endpoint_checks(self):
        case, supplied = next(from_demo(default_demo(), "replay"))
        check_candidate(case)
        for stage in ("interaction", "evidence"):
            check_result(stage, supplied[stage])
        for text in (
            "这杯咖啡加过甜味剂了吗？",
            "Pouvez-vous me dire si vous avez déjà ajouté du sucre à cette tasse de café ?",
        ):
            with self.assertRaises(ValueError):
                check_result("interaction", dict(supplied["interaction"], ask=text))
        with patch.dict(os.environ, SFT_EVIDENCE_MODEL="Qwen/Qwen3-Omni-30B-A3B-Instruct"):
            self.assertEqual(
                load_config(CONFIG)["evidence"].media_format, "video_url+embedded_audio"
            )
            self.assertEqual(
                load_config(CONFIG, overrides={"evidence_model": "tencent/WeMM-Video-35BA3B"})[
                    "evidence"
                ].media_format,
                "video_url+wemm",
            )

    def test_real_media_english_collection_with_stub_transport(self):
        ffmpeg = os.environ.get("FFMPEG", "ffmpeg")
        if not shutil.which(ffmpeg):
            self.skipTest("FFmpeg unavailable")
        cases = list(from_demo(default_demo(), "replay"))
        calls = []

        def stub(url, **kwargs):
            index = len(calls) // 2
            stage = "interaction" if len(calls) % 2 else "evidence"
            case, data = cases[index]
            calls.append(stage)
            body = kwargs["json"]
            content = body["messages"][1]["content"]
            self.assertNotRegex(body["messages"][0]["content"], r"[\u4e00-\u9fff]")
            if stage == "evidence":
                videos = [x["video_url"] for x in content if x["type"] == "video_url"]
                self.assertEqual(len(videos), len(case.observations))
                self.assertTrue(
                    all(
                        x["use_audio"] and x["url"].startswith("data:video/mp4;base64,")
                        for x in videos
                    )
                )
                self.assertNotIn("task_constraint", content[0]["text"])
                self.assertNotRegex(content[0]["text"], r"[\u4e00-\u9fff]")
            else:
                self.assertIsInstance(content, str)
                self.assertNotIn("direct_answer", content)
                self.assertNotIn("base64", content)
                self.assertNotRegex(content, r"[\u4e00-\u9fff]")
            doc = {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": json.dumps(data[stage])}}
                ]
            }
            return SimpleNamespace(status_code=200, content=json.dumps(doc).encode())

        common = ["--config", str(CONFIG), "--workers", "1", "--ffmpeg", ffmpeg]
        with patch("requests.Session.post", side_effect=stub):
            self.assertEqual(self.cli("check", *common)["requests"], 0)
            summary = self.cli("collect", *common)
            self.assertEqual(summary["requests"], {"interaction": 4, "evidence": 4})
            self.assertEqual(summary["instances"], 12)
            self.assertEqual(self.cli("collect", *common)["cache_hits"], 8)
            self.assertEqual(len(calls), 8)
        self.assertTrue((self.out / "README.md").is_file())

    def test_rejected_text_does_not_enter_training_or_cache(self):
        if not shutil.which(os.environ.get("FFMPEG", "ffmpeg")):
            self.skipTest("FFmpeg unavailable")
        _, data = next(from_demo(default_demo(), "replay"))
        data["interaction"]["ask"] = "这里需要什么？"
        result = {"choices": [{"message": {"content": json.dumps(data["interaction"])}}]}
        with patch(
            "requests.Session.post",
            return_value=SimpleNamespace(status_code=200, content=json.dumps(result).encode()),
        ):
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                code = main(
                    [
                        "collect",
                        "--with-evidence",
                        "--limit",
                        "1",
                        "--out",
                        str(self.out),
                        "--config",
                        str(CONFIG),
                    ]
                )
        self.assertEqual(code, 1)
        self.assertEqual((self.out / "instances.jsonl").read_text("utf-8"), "")
        self.assertFalse(list((self.out / "cache").rglob("*.json")))
