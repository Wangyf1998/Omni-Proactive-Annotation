"""Exercise real pilot media and service payloads, intercepting HTTP before transport."""

import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests

from omni.eval.backends import generate, prompt, service

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "eval.example.ini"
PILOT = ROOT / "examples/eval-pilot"
SECRET = "offline-test-placeholder"


def reply(doc, status=200):
    return SimpleNamespace(status_code=status, content=json.dumps(doc).encode("utf-8"))


def chat(text=" A ", finish="stop", **fields):
    return reply({"choices": [{"finish_reason": finish, "message": {"content": text, **fields}}]})


def gemini(finish="STOP"):
    return reply(
        {
            "candidates": [
                {
                    "finishReason": finish,
                    "content": {"parts": [{"thought": True, "text": "hidden"}, {"text": " A "}]},
                }
            ]
        }
    )


class EvalBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ffmpeg = os.environ.get("FFMPEG", "ffmpeg")
        if not shutil.which(cls.ffmpeg):
            raise unittest.SkipTest("FFmpeg required")
        if not (PILOT / "inputs.json").is_file():
            raise unittest.SkipTest("requires the included eval-pilot")
        keys = json.loads((PILOT / "private_keys.json").read_text("utf-8"))
        rows = json.loads((PILOT / "inputs.json").read_text("utf-8"))
        key = next(k for k in keys if k["task"] == "U" and k["origin"] == "authored")
        cls.row = next(row for row in rows if row["id"] == key["id"])
        cls.clip = PILOT / "media" / cls.row["media"]
        cls.sha = hashlib.sha256(cls.clip.read_bytes()).hexdigest()
        cls.reference = key["answer"]["reference"]
        # Even an accidental join of private data must not expose gold or IDs.
        joined = dict(cls.row, **key)
        joined["messages"] = [dict(m, remark="PRIVATE_NOTE") for m in cls.row["messages"]]
        cls.text = prompt(joined)

    def setUp(self):
        for guard in (
            patch.dict(
                os.environ,
                GEMINI_API_KEY=SECRET,
                DASHSCOPE_API_KEY=SECRET,
                DASHSCOPE_WORKSPACE_ID="ws-example",
            ),
            patch("requests.Session.send", side_effect=AssertionError("network forbidden")),
        ):
            guard.start()
            self.addCleanup(guard.stop)
        post = patch("requests.Session.post")
        self.post = post.start()
        self.addCleanup(post.stop)

    def request(self, name, result):
        svc = service(CONFIG, name)
        self.post.reset_mock()
        self.post.return_value = result
        self.assertEqual(generate(svc, self.text, self.clip, self.ffmpeg), "A")
        self.post.assert_called_once()
        args, kwargs = self.post.call_args
        self.assertEqual(args, (svc.route.url,))
        self.assertFalse(kwargs["allow_redirects"])
        body = kwargs["json"]
        encoded = json.dumps(body, ensure_ascii=False)
        for private in (SECRET, self.row["id"], self.clip.name, self.reference, "PRIVATE_NOTE"):
            self.assertTrue(private not in encoded)
        if name == "gemini":
            parts = body["contents"][0]["parts"]
        else:
            self.assertEqual(body["model"], svc.route.model)
            self.assertEqual(len(body["messages"]), 1)
            self.assertEqual(body["messages"][0]["role"], "user")
            parts = body["messages"][0]["content"]
        self.assertEqual(parts[-1]["text"], self.text)
        for msg in self.row["messages"]:
            self.assertIn(msg["text"], self.text)
        self.assertIn(str(self.row["prompt_at_s"]), self.text)
        return body, parts, kwargs["headers"]

    def decode_url(self, part, kind, mime):
        self.assertEqual(part["type"], kind)
        header, payload = part[kind]["url"].split(",", 1)
        self.assertEqual(header, f"data:{mime};base64")
        return base64.b64decode(payload, validate=True)

    def test_qwen_vllm_processes_original_audio_in_video(self):
        for name in ("qwen25", "qwen3"):
            with self.subTest(name=name):
                body, parts, headers = self.request(name, chat())
                self.assertEqual(headers, {})
                self.assertTrue(self.post.call_args.args[0].endswith("/v1/chat/completions"))
                self.assertTrue(body["mm_processor_kwargs"]["use_audio_in_video"])
                self.assertEqual(len(parts), 2)
                raw = self.decode_url(parts[0], "video_url", "video/mp4")
                self.assertEqual(hashlib.sha256(raw).hexdigest(), self.sha)

    def test_minicpm_receives_muted_video_and_one_synchronous_wav(self):
        body, parts, _ = self.request("minicpm", chat())
        self.assertNotIn("mm_processor_kwargs", body)
        self.assertEqual(len(parts), 3)
        video = self.decode_url(parts[0], "video_url", "video/mp4")
        audio = self.decode_url(parts[1], "audio_url", "audio/wav")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "payload.mp4"
            path.write_bytes(video)
            frames = subprocess.run(
                [
                    self.ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-protocol_whitelist",
                    "file",
                    "-i",
                    str(path),
                    "-map",
                    "0",
                    "-f",
                    "framecrc",
                    "-",
                ],
                capture_output=True,
                check=True,
                timeout=60,
            ).stdout
        self.assertIn(b"#media_type 0: video", frames)
        self.assertNotIn(b": audio", frames)
        with wave.open(io.BytesIO(audio), "rb") as wav:
            self.assertEqual(
                (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 16000)
            )
            self.assertAlmostEqual(wav.getnframes() / 16000, self.row["prompt_at_s"], delta=0.05)
            self.assertTrue(any(wav.readframes(wav.getnframes())))

    def test_gemini_native_parts_and_hidden_thoughts(self):
        body, parts, headers = self.request("gemini", gemini())
        self.assertTrue(self.post.call_args.args[0].endswith(":generateContent"))
        self.assertEqual(headers, {"x-goog-api-key": SECRET})
        self.assertEqual(body["generationConfig"]["temperature"], 0)
        self.assertEqual(len(parts), 2)
        inline = parts[0]["inlineData"]
        self.assertEqual(inline["mimeType"], "video/mp4")
        raw = base64.b64decode(inline["data"], validate=True)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), self.sha)

    def test_dashscope_compatible_av(self):
        body, parts, headers = self.request("dashscope", chat())
        self.assertTrue(
            self.post.call_args.args[0].endswith("/compatible-mode/v1/chat/completions")
        )
        self.assertEqual(headers, {"Authorization": "Bearer " + SECRET})
        self.assertNotIn("mm_processor_kwargs", body)
        self.assertEqual(body["modalities"], ["text"])
        self.assertEqual(len(parts), 2)
        raw = self.decode_url(parts[0], "video_url", "video/mp4")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), self.sha)

    def test_reject_failures_without_retries_or_exposing_key(self):
        for name, result in (
            ("qwen25", chat(finish="length")),
            ("qwen3", chat(text=" ")),
            ("dashscope", chat(refusal="refused")),
            ("gemini", gemini("MAX_TOKENS")),
            ("gemini", reply({"candidates": []})),
            ("dashscope", reply({}, 503)),
            ("dashscope", chat(text=SECRET)),
            ("dashscope", requests.Timeout(SECRET)),
        ):
            with self.subTest(name=name):
                self.post.reset_mock()
                self.post.side_effect = [result]
                with self.assertRaises(RuntimeError) as error:
                    generate(service(CONFIG, name), self.text, self.clip, self.ffmpeg)
                self.assertNotIn(SECRET, str(error.exception))
                self.post.assert_called_once()
