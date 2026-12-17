"""Offline tests. The HTTP boundary is replaced with a recording stub."""

import importlib.util
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HAS_DEPS = importlib.util.find_spec("langgraph") is not None
if HAS_DEPS:
    from omni.sft.export import scripts
    from omni.sft.gateway import Gateway, Route, endpoint, load_config, request_body
    from omni.sft.media import Media
    from omni.sft.schema import Candidate, validate
    from omni.sft.windows import batch_weights, instances
    from omni.sft.workflow import Workflow


def fixture(mode="report"):
    def clip(name, start, end):
        return {"file": name + ".mp4", "range_s": [start, end]}

    early = mode in ("continuous", "replay")
    files = {
        "context": clip("context", 0 if mode == "continuous" else 40, 52),
        "prefix": clip("prefix", 40, 45),
        "supplement": clip("supplement", 1, 4) if early else clip("supplement", 47, 51),
    }
    if mode == "continuous":
        files["full"] = clip("full", 1, 45)
    scene, provenance = {
        "continuous": ("S1", "authored_from_evidence"),
        "report": ("S2", "recorded_requested"),
        "test": ("S3", "recorded_test_repurposed"),
        "replay": ("S4", "recorded_history_replayed"),
    }[mode]
    case = Candidate(
        id=scene,
        dataset="toy",
        video_id="v1",
        scene=scene,
        mode=mode,
        files=files,
        task_constraint="private task",
        events=[{"id": 1, "verb": "read"}],
    )
    start = 1.1 if early else 47.2
    facts = {
        "facts": [
            {
                "id": "a",
                "time_s": [41.1, 43.4],
                "ready_s": 42.2,
                "modality": "visual",
                "observation": "context",
                "source_ids": [],
            },
            {
                "id": "b",
                "time_s": [start, start + 1.6],
                "modality": "speech",
                "observation": "feedback",
                "source_ids": [1],
            },
        ],
        "limits": [],
    }
    reply = mode == "continuous"
    action = {
        "goal": "check",
        "slot": "state",
        "ask": "what state?",
        "status": "ok",
        "direct_answer": "done",
        "final_answer": "done",
        "support_ids": ["a", "b"],
        "query_anchor_ids": ["a"],
        "visible_ids": ["a"],
        "held_out_ids": ["b"],
        "offline_ids": [],
        "possibilities": ["A → X", "B → Y"],
        "feedback": {
            "format": "text" if reply else "video",
            "payload": "state A" if reply else "supplement",
            "provenance": provenance,
            "support_ids": ["b"],
        },
    }
    return case, facts, action


def response(data, status=200):
    payload = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}]}
    return SimpleNamespace(status_code=status, content=json.dumps(payload).encode())


@unittest.skipUnless(HAS_DEPS, "install requirements-sft.txt")
class TimingTests(unittest.TestCase):
    def test_four_modes_causal_feedback_and_controls(self):
        for mode in ("continuous", "report", "test", "replay"):
            with self.subTest(mode=mode):
                case, e, a = fixture(mode)
                e = validate("evidence", e, case)
                a = validate("interaction", a, case, e)
                dialogue, direct = scripts(case, a, e)
                t = dialogue["timing"]
                self.assertEqual((t["t0"], t["query_source_s"]), (3, 43))
                self.assertEqual(t["answer_step"], 4 if mode == "continuous" else 5)
                self.assertEqual(direct["timing"]["t0"], direct["timing"]["answer_step"])
                self.assertEqual(
                    t["answer_source_s"], {"continuous": None, "replay": 3}.get(mode, 49)
                )
                before = json.dumps(dialogue["trajectory"][: t["t0"]])
                for secret in ("supplement.mp4", "full.mp4", "context.mp4", "state A", "done"):
                    self.assertNotIn(secret, before)
                self.assertEqual(
                    [s["response"]["type"] for s in dialogue["trajectory"] if s["gate"] == "R"],
                    ["ask", "answer"],
                )

    def test_sft_mask_and_gate_pair(self):
        case, e, a = fixture()
        rows = scripts(case, a, e)
        windows = instances(rows, a, e, 12)
        self.assertEqual(windows, instances(rows, a, e, 12))
        ask, inactive, use, direct = windows
        self.assertEqual(ask["target_step"], inactive["target_step"])
        self.assertEqual(
            [s["inputs"][0] for s in ask["steps"]], [s["inputs"][0] for s in inactive["steps"]]
        )
        self.assertTrue(all(s["gate"] == "S" and s["control_loss"] for s in inactive["steps"]))
        self.assertNotIn("instruction", json.dumps(inactive))
        self.assertNotIn("feedback", json.dumps(ask))
        self.assertEqual(
            [(s["control_loss"], s["text_loss"]) for s in use["steps"] if s["gate"] == "R"],
            [(0, 0), (1, 1)],
        )
        self.assertEqual(sum(s["gate"] == "R" for s in direct["steps"]), 1)
        self.assertAlmostEqual(sum(map(sum, batch_weights(windows))), 6)
        with self.assertRaises(ValueError):
            batch_weights([inactive])

    def test_long_full_control_keeps_old_evidence(self):
        case, e, a = fixture("continuous")
        direct = instances(scripts(case, a, e), a, e, 9)[-1]
        self.assertTrue(direct["extended_for_evidence"])
        self.assertEqual(direct["steps"][0]["step"], 1)

    def test_point_at_open_boundary(self):
        case, e, a = fixture()
        e["facts"][1]["time_s"] = [48.0]
        self.assertEqual(scripts(case, a, e)[0]["timing"]["answer_source_s"], 49)
        e["facts"][1]["time_s"] = [51.0]
        with self.assertRaises(ValueError):
            validate("interaction", a, case, e)

    def test_rejects_hidden_trigger_and_late_evidence(self):
        case, e, a = fixture()
        for change in ({"query_anchor_ids": ["b"]}, {"support_ids": ["a"]}, {"offline_ids": ["a"]}):
            with self.assertRaises(ValueError):
                validate("interaction", dict(a, **change), case, e)
        with self.assertRaises(ValueError):
            validate("interaction", a, case.model_copy(update={"query_s": 42.0}), e)
        e["facts"][0]["ready_s"] = 50
        with self.assertRaises(ValueError):
            validate("evidence", e, case)

    def test_prevents_caption_in_video_feedback(self):
        case, e, a = fixture()
        a["feedback"]["payload"] = "leaked result"
        with self.assertRaises(ValueError):
            validate("interaction", a, case, e)


@unittest.skipUnless(HAS_DEPS, "install requirements-sft.txt")
class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case, self.e, self.a = fixture()
        self.media = Media(self.root, "ffmpeg")
        for c in self.case.files.values():
            (self.root / c.file).write_bytes(c.file.encode())
        self.config = self.root / "settings.ini"
        self.config.write_text(
            "[evidence]\nmodel=omni\nbase_url=http://localhost:8000/v1\n"
            "media_format=video_url+embedded_audio\n[interaction]\nmodel=llm\n"
            "api_key_env=SFT_TEST_KEY\nbase_url=https://api.invalid/v1\n",
            encoding="utf8",
        )
        for ctx in (
            patch.dict(os.environ, SFT_TEST_KEY="offline-unit-key"),
            patch("omni.sft.media.probe"),
            patch("omni.sft.gateway._media", return_value=("AQ==", None)),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.gateway = Gateway(load_config(self.config), 4, "ffmpeg")
        self.graph = Workflow(self.media, self.root, self.gateway)

    def test_transport_separation_cache_and_prompt_invalidation(self):
        with patch(
            "requests.Session.post",
            side_effect=[response(self.e), response(self.a), response(self.a)],
        ) as post:
            result, _, windows = self.graph.run((self.case, {}))
            self.assertEqual(result["status"], "ok", result)
            self.assertEqual(len(windows), 4)
            self.assertEqual(
                self.graph.run((self.case, {}))[0]["trace"]["interaction"]["origin"], "cache"
            )
            first, second = post.call_args_list
            self.assertEqual(first.args[0], "http://localhost:8000/v1/chat/completions")
            self.assertTrue(first.kwargs["json"]["mm_processor_kwargs"]["use_audio_in_video"])
            self.assertNotIn("private task", json.dumps(first.kwargs))
            self.assertNotIn("video_url", json.dumps(second.kwargs))
            self.assertNotIn("Authorization", first.kwargs["headers"])
            self.assertIn("Authorization", second.kwargs["headers"])
            self.graph.prompts["interaction"] += " new"
            self.assertEqual(self.graph.run((self.case, {}))[0]["status"], "ok")
            self.assertEqual(self.gateway.calls, {"evidence": 1, "interaction": 2})
        for f in self.root.rglob("*.json"):
            self.assertNotIn("offline-unit-key", f.read_text("utf-8"))

    def test_shared_cache_under_concurrency(self):
        with patch(
            "requests.Session.post", side_effect=[response(self.e), response(self.a)]
        ) as post:
            items = [(self.case.model_copy(update={"id": str(n)}), {}) for n in range(6)]
            with ThreadPoolExecutor(4) as workers:
                records = list(workers.map(self.graph.run, items))
            self.assertEqual(post.call_count, 2)
            self.assertTrue(all(row[0]["status"] == "ok" for row in records))

    def test_replay_skip_and_with_facts(self):
        with patch("requests.Session.post", return_value=response(self.a)) as post:
            replay = Workflow(self.media, self.root)
            data = {"evidence": self.e, "interaction": self.a}
            self.assertEqual(replay.run((self.case, data))[0]["status"], "ok")
            post.assert_not_called()
            self.assertEqual(self.graph.run((self.case, {"evidence": self.e}))[0]["status"], "ok")
            self.assertEqual(self.gateway.calls, {"evidence": 0, "interaction": 1})
            post.return_value = response({"status": "insufficient", "reason": "unclear"})
            record, rows, _ = self.graph.run((self.case, {}))
            self.assertEqual(record["status"], "insufficient")
            self.assertFalse(rows)
            self.assertEqual(post.call_count, 2)

    def test_errors_count_against_batch_limit_and_no_retry(self):
        self.gateway.max_calls = 1
        with patch("requests.Session.post", return_value=response({}, 503)) as post:
            for part in ("503", "limit"):
                record, rows, _ = self.graph.run((self.case, {}))
                self.assertIn(part, record["reason"])
                self.assertFalse(rows)
            post.assert_called_once()

    def test_split_audio_and_two_clips(self):
        route = Route("http://localhost", "omni", media_format="video_url+audio")
        clips = [self.root / name for name in ("prefix.mp4", "supplement.mp4")]
        with patch("omni.sft.gateway._media", return_value=("one", "two")):
            body = request_body(route, "prompt", "payload", clips, "ffmpeg")
        self.assertNotIn("mm_processor_kwargs", body)
        types = [part["type"] for part in body["messages"][1]["content"]]
        self.assertEqual(types.count("input_audio"), 2)
        self.assertEqual(types.count("video_url"), 2)

    def test_routes_and_input_boundaries(self):
        self.assertTrue(endpoint("http://127.0.0.1:8000").endswith("/v1/chat/completions"))
        for invalid in ("http://public.invalid", "https://token@api.invalid", "https://x/?key=a"):
            with self.assertRaises(ValueError):
                endpoint(invalid)
        bad = deepcopy(self.case)
        bad.files["context"].file = "../out.mp4"
        with self.assertRaises(ValueError):
            self.media.verify(bad)
