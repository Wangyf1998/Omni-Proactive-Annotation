"""Validate configuration and no-network entry points without a project account."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from omni import __main__ as cli
from omni.settings import STAGES, api_credentials, load_config, read_pool


class CommandTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "config.json"
        self.env_file = self.root / "run.env"
        self.pool = self.root / "pool.json"
        self.cfg = json.loads(cli.DEFAULT.read_text(encoding="utf-8"))
        self.cfg["models"] = {k: "" for k in STAGES}
        self.cfg["paths"].update(pool="pool.json", work=".", runs="runs")
        self.cfg["api"].update(
            env_file="run.env", base_url_env="TEST_BASE", api_key_env="TEST_AUTH"
        )
        self.event = dict(
            id="opaque",
            source=dict(dataset="holo", video="fixture", offset=1024, bytes=400),
            stratum="S3",
            start=1,
            end=4,
            events=[[2, 1.9, "action", "broken"], [3, 4, "operator", "unit"]],
        )
        self.pool.write_text(json.dumps([self.event]), encoding="utf-8")
        self.file.write_text(json.dumps(self.cfg), encoding="utf-8")
        self.env_file.write_text(
            "export TEST_BASE='https://example.invalid/v1'\nTEST_AUTH='test-only' # mock\n"
            "EVO_SOLVER_MODEL=ignored\nIGNORED=$(exit 7)\n",
            encoding="utf-8",
        )
        off = patch("socket.socket.connect", side_effect=AssertionError("offline test"))
        off.start()
        self.addCleanup(off.stop)

    def command(self, *args):
        s = io.StringIO()
        with contextlib.redirect_stderr(s), contextlib.redirect_stdout(s):
            rc = cli.main([*args, "--config", str(self.file)])
        self.assertNotIn("test-only", s.getvalue())
        return rc, s.getvalue()

    def test_blank_run_cannot_load_credentials_or_issue_requests(self):
        with (
            patch.object(
                cli, "api_credentials", side_effect=AssertionError("unexpected credentials")
            ),
            patch.object(cli, "Client") as client,
        ):
            code, msg = self.command("run")
            self.assertEqual(code, 2)
            self.assertTrue(all(k in msg for k in STAGES))
            client.assert_not_called()
            self.assertFalse((self.root / "runs").exists())

    def test_plan_only_counts_events_ignores_reversed_times(self):
        r = read_pool(self.pool)
        self.assertEqual(r[0]["events"], self.event["events"][1:])
        self.assertEqual(len(r[0]["excluded_intervals"]), 1)
        rc, msg = self.command("plan")
        self.assertEqual(rc, 0)
        self.assertIn("S3", msg)
        self.assertFalse((self.root / "runs").exists())

    def test_credential_file_never_selects_a_model(self):
        cfg = load_config(self.file)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                api_credentials(cfg["api"]), ("https://example.invalid/v1", "test-only")
            )
            self.assertTrue(all(not v for v in cfg["models"].values()))
            self.assertNotIn("TEST_AUTH", os.environ)
            self.env_file.write_text(
                "TEST_BASE=https://example.invalid\nTEST_AUTH=$(exit 7)", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                api_credentials(cfg["api"])

    def test_rejects_bad_identifiers_and_repeated_source_indexes(self):
        for bad in [[self.event, self.event], [dict(self.event, id="../invalid")]]:
            self.pool.write_text(json.dumps(bad), encoding="utf-8")
            self.assertEqual(self.command("plan")[0], 2)

    def test_user_can_lower_but_not_raise_cap_at_invocation(self):
        self.cfg["models"] = {stage: "fixture" for stage in STAGES}
        self.file.write_text(json.dumps(self.cfg), encoding="utf-8")
        with patch.object(cli, "Client") as client:
            self.assertEqual(
                self.command("run", "--max-calls", str(self.cfg["sampling"]["max_calls"] + 1))[0], 2
            )
            client.assert_not_called()

    def test_models_are_not_sourced_from_legacy_env(self):
        with patch.dict(os.environ, {"EVO_SOLVER_MODEL": "unused", "EVO_REVIEW_MODEL": "unused"}):
            self.assertEqual(self.command("run")[0], 2)

    def test_cannot_raise_limit_by_editing_config(self):
        self.cfg["sampling"]["max_calls"] = 29
        self.file.write_text(json.dumps(self.cfg), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "28"):
            load_config(self.file)

    def test_blank_or_independent_media_credentials(self):
        api = self.cfg["api"]
        api.update(media_base_url_env="VIDEO_BASE", media_api_key_env="")
        self.file.write_text(json.dumps(self.cfg), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "media_api_key_env"):
            load_config(self.file)
        api.update(media_api_key_env="VIDEO_KEY")
        self.file.write_text(json.dumps(self.cfg), encoding="utf8")
        with (
            patch.dict(
                os.environ,
                {"VIDEO_BASE": "https://video.invalid", "VIDEO_KEY": "unit-only"},
                clear=True,
            ),
            patch.object(cli, "Client") as client,
        ):
            client.side_effect = [lambda m, t, p: "text", lambda m, t, p: "video"]
            route = cli.routing_client(load_config(self.file)["api"], "unused")
            self.assertEqual(route("x", "y", None), "text")
            self.assertEqual(route("x", "y", self.root / "empty.mp4"), "video")
            self.assertEqual(client.call_count, 2)
            self.assertEqual(
                client.call_args_list[0].args[:2], ("https://example.invalid/v1", "test-only")
            )
            self.assertEqual(
                client.call_args_list[1].args[:2], ("https://video.invalid", "unit-only")
            )

    def test_no_call_with_unknown_config(self):
        self.cfg["models"]["oops"] = "ignored"
        self.file.write_text(json.dumps(self.cfg), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_config(self.file)
