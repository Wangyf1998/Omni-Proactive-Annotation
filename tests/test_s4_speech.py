"""No audio leaves the test process. Capture requests at the HTTP boundary."""

import io
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from omni.s4.speech import Speech, verify_readback

CONFIG = """\
[asr]
base_url = http://127.0.0.1:8080/v1
model = asr-test
api_key_env = MOCK_SPEECH_TOKEN
timeout_s = 11
language =
[tts]
base_url = https://example.invalid/api/v1/
model = tts-test
voice = mock-preset
"""


def pcm():
    stream = io.BytesIO()
    with wave.open(stream, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(b"\x05\x08" * 1600)
    return stream.getvalue()


class SpeechTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = Path(tmp.name) / "models.ini"
        self.config.write_text(CONFIG, encoding="utf-8")
        self.src = Path(tmp.name) / "private-video-id.wav"
        self.src.write_bytes(pcm())
        self.dest = Path(tmp.name) / "output.wav"
        self.budget = Mock()
        self.speech = Speech(self.config, self.budget)
        for switch in (
            patch.dict(os.environ, MOCK_SPEECH_TOKEN="token-for-test"),
            patch("requests.Session"),
        ):
            session = switch.start()
            self.addCleanup(switch.stop)
        self.session = session.return_value.__enter__.return_value
        self.post = self.session.post
        self.response = self.post.return_value.__enter__.return_value
        self.response.status_code = 200

    def test_asr_private_filename_and_empty_transcript(self):
        self.response.iter_content.return_value = [b'{"text":', b'"   "}']
        self.assertEqual(self.speech.transcribe(self.src), "")
        self.budget.assert_called_once_with("asr")
        self.assertFalse(self.session.trust_env)
        args, kwargs = self.post.call_args
        self.assertEqual(args[0], "http://127.0.0.1:8080/v1/audio/transcriptions")
        self.assertEqual(kwargs["data"], {"model": "asr-test", "response_format": "json"})
        self.assertEqual(kwargs["files"]["file"], ("audio.wav", pcm(), "audio/wav"))
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer token-for-test")
        self.assertEqual(kwargs["timeout"], 11)
        self.assertFalse(kwargs["allow_redirects"])
        self.assertTrue(kwargs["stream"])

    def test_synthesize_then_readback(self):
        self.config.write_text(CONFIG.replace("language =", "language = en"), encoding="utf-8")
        client = Speech(self.config, self.budget)
        self.response.iter_content.side_effect = [[pcm()], [b'{"text":"It was 11."}']]
        client.synthesize("It was eleven.", self.dest)
        self.assertEqual(self.dest.read_bytes(), pcm())
        args, kwargs = self.post.call_args
        self.assertEqual(args[0], "https://example.invalid/api/v1/audio/speech")
        self.assertEqual(
            kwargs["json"],
            {
                "model": "tts-test",
                "response_format": "wav",
                "input": "It was eleven.",
                "voice": "mock-preset",
            },
        )
        self.assertNotIn("Authorization", kwargs["headers"])
        verify_readback("It was eleven.", client.transcribe(self.dest))
        self.assertEqual(self.post.call_args.kwargs["data"]["language"], "en")
        self.assertEqual([c.args[0] for c in self.budget.call_args_list], ["tts", "asr"])

    def test_budget_before_dispatch(self):
        self.budget.side_effect = RuntimeError("cap reached")
        with self.assertRaisesRegex(RuntimeError, "cap reached"):
            self.speech.transcribe(self.src)
        self.post.assert_not_called()

    def test_bad_routes_and_keys_before_dispatch(self):
        for base in (
            "http://remote.invalid/v1",
            "https://user:pwd@test.invalid/v1",
            "https://test.invalid/v1?key=x",
        ):
            self.config.write_text(
                CONFIG.replace("http://127.0.0.1:8080/v1", base), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                Speech(self.config, self.budget).transcribe(self.src)
        self.config.write_text(CONFIG + "api_key = forbidden\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            Speech(self.config, self.budget)
        with patch.dict(os.environ, MOCK_SPEECH_TOKEN=""), self.assertRaises(ValueError):
            self.speech.transcribe(self.src)
        self.budget.assert_not_called()
        self.post.assert_not_called()

    def test_redirect_and_transport_fail_closed(self):
        self.response.status_code = 302
        with self.assertRaisesRegex(RuntimeError, "302"):
            self.speech.transcribe(self.src)
        self.post.side_effect = requests.RequestException("private-data")
        with self.assertRaisesRegex(RuntimeError, "^asr request failed, no retry$"):
            self.speech.transcribe(self.src)
        self.assertEqual(self.budget.call_count, 2)
        self.assertEqual(self.post.call_count, 2)

    def test_asr_response_checks(self):
        for data in (b"malformed", b'{"text": null}', b"[]", b"{}"):
            self.response.iter_content.return_value = [data]
            with self.assertRaises(ValueError):
                self.speech.transcribe(self.src)
        self.response.iter_content.return_value = [b'{"text":"token-for-test"}']
        with self.assertRaises(RuntimeError):
            self.speech.transcribe(self.src)
        self.response.iter_content.return_value = [b'{"text":', b'"A"}']
        with (
            patch("omni.s4.speech._JSON_LIMIT", 10),
            self.assertRaisesRegex(ValueError, "too large"),
        ):
            self.speech.transcribe(self.src)

    def test_audio_checked_before_upload_or_publish(self):
        for data in (pcm()[:-8], b"not audio", b""):
            self.response.iter_content.return_value = [data]
            with self.assertRaises(ValueError):
                self.speech.synthesize("Four", self.dest)
            self.assertFalse(self.dest.exists())
            self.src.write_bytes(data)
            with self.assertRaises(ValueError):
                self.speech.transcribe(self.src)
        self.assertEqual(self.budget.call_count, 3)

    def test_readback_semantic_changes_fail_closed(self):
        verify_readback("Twenty-one, on the left.", "21 on the LEFT")
        verify_readback("Two point five grams.", "2.5 grams")
        verify_readback(".3 mm", "0.3 mm")
        verify_readback("1,000 items", "1000 items")
        verify_readback("还差一件。", "还差一件")
        for text, heard in (
            ("Twelve", "Eleven"),
            ("It did not turn", "It did turn"),
            ("On the left", "On the right"),
            ("One two", "12"),
            ("1.2 g", "12 g"),
            (".3 mm", "3 mm"),
            ("-2", "2"),
            ("2 - 4", "2 4"),
            ("Six", ""),
            ("", ""),
        ):
            with self.subTest(text=text, heard=heard), self.assertRaises(ValueError):
                verify_readback(text, heard)
