"""Offline tests. The only transports here are mocks."""

import base64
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
from unittest.mock import Mock, patch

from omni.client import Client, ClientError, parse_response

BASE = "https://test.invalid"
TEST_KEY = "placeholder-for-offline-test"
ROLE = "fixture-stage"
FFMPEG = os.getenv("FFMPEG") or shutil.which("ffmpeg")


def response(content, status=200):
    return SimpleNamespace(status_code=status, headers={}, content=json.dumps(content).encode())


def chat(text):
    return {
        "id": "answer-1",
        "choices": [{"message": {"content": text}}],
        "usage": {"total_tokens": 12},
    }


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.post = Mock(return_value=response(chat('{"ok": true}')))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mp4 = Path(tmp.name) / "private-name.mp4"
        self.mp4.write_bytes(b"\x00\x00\x00\x20ftypisom")

    def client(self, base=BASE, **kw):
        return Client(base, TEST_KEY, post=self.post, **kw)

    def test_standalone_request_and_audit(self):
        for suffix in ("", "/", "/v1", "/v1/", "/v1/chat/completions/"):
            self.post.reset_mock()
            result = self.client(BASE + suffix)(ROLE, "输入")
            self.post.assert_called_once()
            args, kwargs = self.post.call_args
            self.assertEqual(args[0], BASE + "/v1/chat/completions")
            self.assertFalse(kwargs["allow_redirects"])
            self.assertEqual(kwargs["headers"]["Authorization"], "Bearer " + TEST_KEY)
            self.assertEqual(
                kwargs["json"], {"model": ROLE, "messages": [{"role": "user", "content": "输入"}]}
            )
            self.assertEqual(result["provider_id"], "answer-1")
            self.assertEqual(result["usage"], {"total_tokens": 12})
            self.assertEqual(result["raw"], self.post.return_value.content)
            self.assertEqual(result["json"], {"ok": True})

    @unittest.skipUnless(FFMPEG, "Set FFMPEG to run the real codec test")
    def test_real_dual_track_encoding_with_offline_transport(self):
        subprocess.run(
            [
                FFMPEG,
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=96x64:r=25:d=1",
                "-f",
                "lavfi",
                "-i",
                "sine=f=400:r=48000:d=1",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                str(self.mp4),
            ],
            check=True,
            timeout=30,
        )
        self.client(ffmpeg=FFMPEG, media_format="video_url+audio")(ROLE, "prompt", self.mp4)
        parts = self.post.call_args.kwargs["json"]["messages"][0]["content"]
        self.assertEqual(
            base64.b64decode(parts[1]["video_url"]["url"].split(",")[1]), self.mp4.read_bytes()
        )
        audio = base64.b64decode(parts[2]["input_audio"]["data"])
        with wave.open(io.BytesIO(audio)) as reader:
            self.assertEqual(reader.getframerate(), 16000)
            self.assertAlmostEqual(reader.getnframes() / 16000, 1, delta=0.05)

    def test_reject_invalid_config_before_calls(self):
        for base in (
            "http://test.invalid",
            "https://user@test.invalid",
            BASE + "/?x=1",
            BASE + "#fragment",
            BASE + "/../x",
            BASE + "/\r\n",
        ):
            with self.assertRaises(ValueError):
                self.client(base)
        for kw in ({"media_format": "auto"}, {"timeout_s": 0}, {"max_media_mb": -1}):
            with self.assertRaises(ValueError):
                self.client(**kw)
        for model in ("", None, "  "):
            with self.assertRaises(ValueError):
                self.client()(model, "prompt")
        with self.assertRaises(ValueError):
            self.client(media_format="gemini_inline")("../escape", "prompt")
        self.post.assert_not_called()

    @patch("omni.client.subprocess.run")
    def test_embedded_audio_request(self, run):
        api = self.client(media_format="video_url+embedded_audio")
        api(ROLE, "prompt", self.mp4)
        body = self.post.call_args.kwargs["json"]
        self.assertEqual(body["mm_processor_kwargs"], {"use_audio_in_video": True})
        self.assertEqual([p["type"] for p in body["messages"][0]["content"]], ["text", "video_url"])
        api(ROLE, "text only")
        self.assertNotIn("mm_processor_kwargs", self.post.call_args.kwargs["json"])
        self.assertEqual(self.post.call_count, 2)

    @patch("omni.client.subprocess.run")
    def test_video_url(self, run):
        self.client()(ROLE, "prompt", self.mp4)
        parts = self.post.call_args.kwargs["json"]["messages"][0]["content"]
        self.assertEqual([p["type"] for p in parts], ["text", "video_url"])
        url = parts[1]["video_url"]["url"]
        self.assertTrue(url.startswith("data:video/mp4;base64,"))
        self.assertEqual(base64.b64decode(url.split(",")[1]), self.mp4.read_bytes())
        self.assertNotIn(self.mp4.name, str(parts))
        self.assertIn("0:a:0", run.call_args.args[0])

    @patch("omni.client.subprocess.run")
    def test_video_and_audio(self, run):
        pcm = b"\x01\x00" * 80
        run.return_value.stdout = pcm
        self.client(media_format="video_url+audio")(ROLE, "prompt", self.mp4)
        parts = self.post.call_args.kwargs["json"]["messages"][0]["content"]
        self.assertEqual([p["type"] for p in parts], ["text", "video_url", "input_audio"])
        self.assertEqual(parts[2]["input_audio"]["format"], "wav")
        with wave.open(io.BytesIO(base64.b64decode(parts[2]["input_audio"]["data"]))) as reader:
            self.assertEqual((reader.getnchannels(), reader.getframerate()), (1, 16000))
            self.assertEqual(reader.readframes(reader.getnframes()), pcm)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd.count("-i"), 1)
        self.assertEqual(cmd[cmd.index("-i") + 1], str(self.mp4.resolve()))

    @patch("omni.client.subprocess.run")
    def test_native_body_and_response(self, _):
        parts = [{"thought": True, "text": "omitted"}, {"text": '{"v":'}, {"text": "1}"}]
        self.post.return_value = response(
            {
                "responseId": "native-id",
                "usageMetadata": {"totalTokenCount": 7},
                "candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}],
            }
        )
        result = self.client(media_format="gemini_inline")(ROLE, "prompt", self.mp4)
        args, kwargs = self.post.call_args
        self.assertEqual(args[0], BASE + "/v1beta/models/" + ROLE + ":generateContent")
        self.assertEqual(kwargs["headers"], {"x-goog-api-key": TEST_KEY})
        blob = kwargs["json"]["contents"][0]["parts"][0]["inlineData"]
        self.assertEqual(blob["mimeType"], "video/mp4")
        self.assertEqual(base64.b64decode(blob["data"]), self.mp4.read_bytes())
        self.assertEqual(result["json"], {"v": 1})
        self.assertEqual(result["provider_id"], "native-id")
        self.assertEqual(result["usage"]["totalTokenCount"], 7)

    @patch("omni.client.subprocess.run")
    def test_no_downgrade_on_media_failure(self, run):
        with self.assertRaises(ValueError):
            self.client(max_media_mb=1e-6)(ROLE, "prompt", self.mp4)
        run.assert_not_called()
        run.side_effect = subprocess.CalledProcessError(1, ["ffmpeg"])
        with self.assertRaises(ValueError):
            self.client()(ROLE, "prompt", self.mp4)
        run.side_effect = None
        run.return_value.stdout = b""
        with self.assertRaises(ValueError):
            self.client(media_format="video_url+audio")(ROLE, "prompt", self.mp4)
        self.post.assert_not_called()

    def test_transport_failure_and_redirection(self):
        self.post.return_value = response(chat("{}"), status=302)
        result = self.client()(ROLE, "prompt")
        self.assertEqual(result["status"], 302)
        self.assertIsNone(result["json"])
        self.post.assert_called_once()
        self.post.side_effect = RuntimeError(TEST_KEY + " prompt")
        with self.assertRaises(ClientError) as ctx:
            self.client()(ROLE, "prompt")
        self.assertNotIn(TEST_KEY, str(ctx.exception))
        self.assertNotIn("prompt", str(ctx.exception))
        self.assertEqual(self.post.call_count, 2)
        self.post.side_effect = None
        self.post.return_value = response(chat(TEST_KEY))
        with self.assertRaises(ClientError):
            self.client()(ROLE, "prompt")

    def test_json_validation(self):
        def parse(text):
            return parse_response(response(chat(text)).content)

        fence = chr(96) * 3
        self.assertEqual(parse(fence + 'json\n{"k":42}\n' + fence), {"k": 42})
        self.assertEqual(parse([{"type": "text", "text": "{}"}]), {})
        for data in (
            "prose {}",
            "[]",
            "null",
            '{"a":1,"a":2}',
            '{"x":NaN}',
            '{"n":1e999}',
            {"reply": 1},
        ):
            self.assertIsNone(parse(data))
        doc = chat("{}")
        doc["choices"][0]["finish_reason"] = "length"
        self.assertIsNone(parse_response(response(doc).content))
        self.assertIsNone(parse_response(b"no JSON"))


if __name__ == "__main__":
    unittest.main()
