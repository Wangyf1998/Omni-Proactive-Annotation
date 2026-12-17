"""Only mock transports. Optional codec test uses testsrc and a sine tone."""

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

from omni.client import ClientError
from omni.trial_media import observe

FFMPEG = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
JPG = b"\xff\xd8fake\xff\xd9"
KEY = "offline-test-key"


def frame_info(times):
    rows = [f"[Parsed_showinfo_0 @ x] n: {i} pts: {i} pts_time:{t}" for i, t in enumerate(times)]
    return SimpleNamespace(stderr="\n".join(rows).encode())


class ObserveTests(unittest.TestCase):
    @patch("omni.trial_media.subprocess.run")
    def test_speech_only_never_sends_text_or_fabricates_time(self, run):
        run.return_value.stdout = b"\x01\x02" * 250
        self.post.return_value = SimpleNamespace(status_code=200, headers={},
            content=b'{"choices":[{"message":{"content":"synthetic"}}]}')
        res = observe(role="audio", path=self.path, model="qwen-audio-3.0-asr-flash",
                      base_url="https://test.invalid", prompt="not to be sent", api_key=KEY,
                      post=self.post, ffmpeg="ffmpeg", timeout_s=10, max_media_mb=1)
        body = self.post.call_args.kwargs["json"]
        self.assertNotIn("not to be sent", str(body))
        self.assertEqual(res["json"]["transcript"], "synthetic")
        self.assertEqual(res["json"]["mode"], "speech_only")
        self.assertEqual(res["json"]["facts"], [])
        self.assertEqual(res["json"]["words_ms"], [])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "private-file.mp4"
        self.path.write_bytes(b"\x00\x00\x00\x20ftypisom-source-metadata")
        self.post = Mock()

    def send(self, role, native=False, **kwargs):
        reply = (
            {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}
            if native else {"choices": [{"message": {"content": '{"ok": true}'}}]}
        )
        self.post.reset_mock()
        self.post.return_value = SimpleNamespace(
            status_code=200, content=json.dumps(reply).encode(), headers={}
        )
        result = observe(
            role=role, path=self.path, model="unit", base_url="https://test.invalid",
            prompt="test prompt", api_key=KEY, post=self.post, ffmpeg=FFMPEG or "ffmpeg",
            timeout_s=10, max_media_mb=kwargs.get("limit", 2), native=native,
        )
        self.assertEqual(result["json"], {"ok": True})
        self.post.assert_called_once()
        url, = self.post.call_args.args
        params = self.post.call_args.kwargs
        self.assertTrue(url.endswith("/models/unit:generateContent" if native else "/chat/completions"))
        self.assertFalse(params["allow_redirects"])
        body = params["json"]
        self.assertNotIn(KEY, str(body))
        self.assertNotIn(self.path.name, str(body))
        self.assertNotIn(base64.b64encode(self.path.read_bytes()).decode(), str(body))
        parts = body["contents"][0]["parts"] if native else body["messages"][0]["content"]
        self.assertEqual(parts[0]["text"], "test prompt")
        return parts[1:]

    @patch("omni.trial_media.subprocess.run")
    def test_audio_payloads(self, run):
        pcm = b"\x01\x02" * 800
        run.return_value.stdout = pcm
        for native in (True, False):
            part, = self.send("audio", native)
            if native:
                obj = part["inlineData"]
                self.assertEqual(obj["mimeType"], "audio/wav")
            else:
                obj = part["input_audio"]
                self.assertEqual(obj["format"], "wav")
            with wave.open(io.BytesIO(base64.b64decode(obj["data"]))) as w:
                self.assertEqual(w.getparams()[:4], (1, 2, 16000, 800))
                self.assertEqual(w.readframes(800), pcm)
            cmd = run.call_args.args[0]
            self.assertIn("-vn", cmd)
            self.assertEqual(cmd[cmd.index("-i") + 1], str(self.path.resolve()))
            self.assertEqual(cmd.count("-i"), 1)

    @patch("omni.trial_media.subprocess.run")
    def test_frame_payloads_and_real_timestamps(self, run):
        for native in (True, False):
            run.side_effect = [
                frame_info([0, .12, .48, .88, 1]), SimpleNamespace(stdout=JPG * 3)
            ]
            parts = self.send("visual", native)
            self.assertEqual(len(parts), 6)
            for label, t in zip(parts[::2], [0, .48, 1]):
                self.assertIn(f"{t:.3f} s", label["text"])
            for part in parts[1::2]:
                if native:
                    self.assertEqual(part["inlineData"]["mimeType"], "image/jpeg")
                    b64 = part["inlineData"]["data"]
                else:
                    url = part["image_url"]["url"]
                    self.assertTrue(url.startswith("data:image/jpeg;base64,"))
                    b64 = url.split(",")[1]
                self.assertEqual(base64.b64decode(b64), JPG)
            for call in run.call_args_list:
                cmd = call.args[0]
                self.assertIn("-an", cmd)
                self.assertEqual(cmd.count("-i"), 1)
                self.assertEqual(cmd[cmd.index("-i") + 1], str(self.path.resolve()))

    @patch("omni.trial_media.subprocess.run")
    def test_cap_long_clips(self, run):
        run.side_effect = [frame_info(range(100)), SimpleNamespace(stdout=JPG * 24)]
        parts = self.send("visual")
        self.assertEqual(len(parts), 48)
        self.assertIn("99.000 s", parts[-2]["text"])

    @patch("omni.trial_media.subprocess.run")
    def test_bad_input_never_sent(self, run):
        for role, outputs in [
            ("unknown", []),
            ("visual", [frame_info([])]),
            ("visual", [frame_info([0, .5]), SimpleNamespace(stdout=JPG)]),
            ("audio", [SimpleNamespace(stdout=b"")]),
            ("audio", [SimpleNamespace(stdout=b"\0" * 1000)]),
            ("audio", [OSError(self.path.name)]),
        ]:
            run.side_effect = outputs
            with self.assertRaises(ValueError) as error:
                self.send(role, limit=.0002)
            self.assertNotIn(self.path.name, str(error.exception))
            self.post.assert_not_called()

    @patch("omni.trial_media.subprocess.run")
    def test_transport_error_no_retry(self, run):
        run.return_value.stdout = b"\1\2"
        self.post.side_effect = OSError(KEY)
        with self.assertRaises(ClientError) as error:
            self.send("audio")
        self.assertNotIn(KEY, str(error.exception))
        self.post.assert_called_once()

    @unittest.skipUnless(FFMPEG, "Set FFMPEG for the optional offline codec test")
    def test_synthetic_prefix(self):
        subprocess.run([
            FFMPEG, "-nostdin", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=96x64:r=25:d=1",
            "-f", "lavfi", "-i", "sine=f=350:r=48000:d=1",
            "-c:v", "libx264", "-c:a", "aac", "-metadata", "title=private-data",
            str(self.path),
        ], check=True, timeout=30)
        images = self.send("visual")[1::2]
        self.assertEqual(len(images), 3)
        for part in images:
            raw = base64.b64decode(part["image_url"]["url"].split(",")[1])
            self.assertEqual((raw[:2], raw[-2:]), (b"\xff\xd8", b"\xff\xd9"))
            self.assertNotIn(b"private-data", raw)
        audio, = self.send("audio", True)
        with wave.open(io.BytesIO(base64.b64decode(audio["inlineData"]["data"]))) as w:
            self.assertAlmostEqual(w.getnframes() / 16000, 1, delta=.05)
