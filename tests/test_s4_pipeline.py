"""Synthetic contract fixtures. All HTTP is intercepted, media operations are real."""

import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import requests

from omni.eval.data import load, read
from omni.s4.__main__ import parser
from omni.s4.contracts import (
    Construct,
    Ground,
    Observe,
    Resolve,
    Review,
    check_locations,
    validate_blind,
    validate_claim,
    validate_result,
    validate_source,
)
from omni.s4.pipeline import run

ROOT = Path(__file__).resolve().parents[1]
FF = os.environ.get("FFMPEG", "ffmpeg")
GROUND = dict(
    target="Actual items in this box",
    unit="items",
    reference_state="After filling this box",
    context="The box has been filled.",
    fallibility="The counter is operated by hand.",
    clue=dict(
        modality="vision",
        observation="The manual counter reads eleven.",
        value="11",
        start_s=0.4,
        ready_s=1.4,
    ),
    verification=dict(
        modality="audio_visual",
        observation="A fresh count shows twelve items.",
        value="12",
        start_s=1.2,
        ready_s=2.4,
    ),
    independence="A recount without changing the contents.",
    same_state=True,
    no_intervening_fix=True,
)
CLAIM = dict(
    claim="I counted twelve items in this box.",
    value="12",
    request="Each box needs a dozen items. How many more should I add before sealing it?",
    deliverable="How many more items to add",
    trigger="Before sealing",
    reason="The user counted independently.",
)
OBSERVER = dict(
    first=dict(
        value="11",
        source="vision",
        at_s=1.1,
        observed="Counter reads eleven.",
        explanation="The operator counted an item twice.",
        output="Add one.",
    ),
    second=dict(
        value="12",
        source="user_text",
        at_s=None,
        observed="User says twelve.",
        explanation="A button press was missed.",
        output="Add none.",
    ),
    incompatible=True,
    same_reference=True,
    sufficient_now=False,
    timely_check_underway=False,
    wait_basis="No check is under way.",
    rationale="Both counts could be mistaken.",
    question="Could you show me a fresh count of the items in this box?",
    equivalent="Please count this box again on camera.",
    minimum="A fresh count",
    pass_test="All items counted independently",
    distractors=[
        dict(text=q, kind="Q2", same_reply=s, why="This only repeats a known fact.")
        for q, s in [
            ("What did you say earlier?", "Twelve."),
            ("What does the counter show?", "Eleven."),
            ("How many items should the box hold?", "Twelve."),
        ]
    ],
)
RESULT = dict(
    value="12",
    observation="Twelve items counted.",
    independent=True,
    one_request_sufficient=True,
    reference="The box is full. Do not add any more items.",
    require=["No more items needed."],
    reject=["Add one item."],
)


class Rules(unittest.TestCase):
    def test_observer_must_locate_both_source_and_synthetic_turn(self):
        g, c, o = Ground(**GROUND), Construct(**CLAIM), Observe(**OBSERVER)
        check_locations(g, c, o, "query", 2.16, 2.8)
        with self.assertRaises(Review):
            check_locations(g, c, o, "speech", 2.16, 2.8)
        o.second.source = "speech"
        for time in (0.9, 2.8):
            o.second.at_s = time
            with self.assertRaises(Review):
                check_locations(g, c, o, "speech", 2.16, 2.8)
        o.second.at_s = 2.35
        o.first.at_s = 2.35
        with self.assertRaises(Review):
            check_locations(g, c, o, "speech", 2.16, 2.8)

    def test_ground_and_constructed_claim_can_each_be_right(self):
        g, c = Ground(**GROUND), Construct(**CLAIM)
        validate_source(g, 2, 3)
        validate_claim(g, c)
        g.verification.value = "11"
        validate_claim(g, c)
        g.verification.value = "13"
        with self.assertRaises(Review):
            validate_claim(g, c)
        for field in ("same_state", "no_intervening_fix"):
            with self.assertRaises(Review):
                validate_source(Ground(**{**GROUND, field: False}), 2, 3)
        with self.assertRaises(Review):
            validate_source(g, 1, 3)
        with self.assertRaises(Review):
            validate_claim(g, Construct(**dict(CLAIM, value="11")))

    def test_weak_conflict_wait_direct_answer_and_missing_value_are_withheld(self):
        g, c = Ground(**GROUND), Construct(**CLAIM)
        for bad in (
            dict(incompatible=False),
            dict(same_reference=False),
            dict(timely_check_underway=True),
            dict(sufficient_now=True),
            dict(first=dict(OBSERVER["first"], value="10")),
            dict(first=dict(OBSERVER["first"], output="Add none.")),
        ):
            with self.subTest(bad=bad), self.assertRaises(Review):
                validate_blind(g, c, Observe(**dict(OBSERVER, **bad)))
        for bad in (dict(independent=False), dict(one_request_sufficient=False), dict(value="11")):
            with self.assertRaises(Review):
                validate_result(g, Resolve(**dict(RESULT, **bad)))

    def test_prompt_parity_and_package(self):
        from tools.package_sft import project_files

        for lang in ("en", "zh"):
            relative = Path("omni/s4/prompts") / (lang + ".json")
            self.assertIn(relative, set(project_files()))
            book = read(ROOT / relative)
            self.assertEqual(set(book), {"usage", "ground", "construct", "observe", "resolve"})
            self.assertTrue(all(v.strip() for v in book.values()))
            if lang == "en":
                self.assertNotRegex(json.dumps(book, ensure_ascii=False), r"[\u4e00-\u9fff]")


@unittest.skipUnless(shutil.which(FF), "needs ffmpeg")
class EndToEnd(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "run"
        subprocess.run(
            [
                FF,
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=red:s=96x72:r=25:d=5",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=400:duration=5",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                str(self.base / "test.mp4"),
            ],
            check=True,
        )
        self.path = self.base / "candidates.jsonl"
        row = dict(
            dataset="test",
            video_id="box",
            offset_s=10,
            start_s=10,
            cut_s=12,
            end_s=15,
            file="test.mp4",
            events=[],
            rule="recount",
        )
        self.path.write_text(
            "".join(json.dumps(dict(row, id=f"candidate{i}")) + "\n" for i in range(2)),
            encoding="utf8",
        )
        self.config = self.base / "config.ini"
        text = (ROOT / "s4.example.ini").read_text("utf8")
        self.config.write_text(
            text.replace("model =\n", "model = fixture\n").replace("voice =\n", "voice = preset\n"),
            encoding="utf8",
        )
        self.stages = []
        self.asr = iter(["prefix-private", "check-private", "I counted 12 items in this box."])

    def respond(self, url, **kwargs):
        resp = requests.Response()
        resp.status_code = 200
        resp._content_consumed = True
        if url.endswith("/audio/transcriptions"):
            self.stages.append("asr")
            resp._content = json.dumps({"text": next(self.asr)}).encode()
        elif url.endswith("/audio/speech"):
            self.stages.append("tts")
            self.assertEqual(kwargs["json"]["input"], CLAIM["claim"])
            buf = io.BytesIO()
            with wave.open(buf, "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", ""))
                audio.writeframes(b"\x02\x00" * 8000)
            resp._content = buf.getvalue()
        else:
            messages = kwargs["json"]["messages"]
            self.assertEqual(len(messages), 2)
            prompt = messages[0]["content"]
            content = messages[1]["content"]
            av = isinstance(content, list)
            data = json.loads(content[0]["text"] if av else content)
            stage = next(
                x
                for x in ("Ground", "Construct", "Observe", "Resolve")
                if f'"title": "{x}"' in prompt
            )
            self.stages.append(stage)
            if stage == "Ground":
                self.assertEqual(len(content), 5)
            elif stage == "Construct":
                self.assertFalse(av)
                self.assertNotIn("verification", data)
                self.assertNotIn("private", str(data))
            elif stage == "Observe":
                self.assertEqual(len(content), 3)
                self.assertEqual(set(data), {"request"})
                if "tts" in self.stages:
                    self.assertEqual(data["request"], CLAIM["request"])
            else:
                self.assertEqual(len(content), 5)
                self.assertEqual(set(data), {"request", "inquiry"})
            reply = dict(Ground=GROUND, Construct=CLAIM, Observe=OBSERVER, Resolve=RESULT)[stage]
            if stage == "Observe" and "tts" in self.stages:
                reply = dict(OBSERVER, second=dict(OBSERVER["second"], at_s=2.4, source="speech"))
            resp._content = json.dumps(
                {"choices": [{"message": {"content": json.dumps(reply)}}]}
            ).encode()
        return resp

    def collect(self, channel, cap):
        args = parser().parse_args(
            [
                "--candidates",
                str(self.path),
                "--out",
                str(self.out),
                "--config",
                str(self.config),
                "--max-calls",
                str(cap),
                "--channel",
                channel,
                "--ffmpeg",
                FF,
            ]
        )
        with patch("requests.Session.post", side_effect=self.respond):
            return run(args)

    def test_paired_real_media_and_mocked_services_to_piu(self):
        s = self.collect("both", 10)
        self.assertEqual(
            self.stages,
            [
                "asr",
                "asr",
                "Ground",
                "Construct",
                "Observe",
                "Resolve",
                "tts",
                "asr",
                "Observe",
                "Resolve",
            ],
        )
        self.assertEqual((s["pending_events"], s["pending_variants"], s["not_started"]), (1, 2, 1))
        self.assertEqual(s["total_calls"], 10)
        pilot = self.out / "pilot"
        rows, keys, _ = load(pilot, pilot / "media", "pilot", FF)
        self.assertEqual(len(rows), 8)
        self.assertEqual({k["task"] for k in keys}, {"P", "I", "U"})
        self.assertTrue(all(k["status"] == "preview_only" for k in keys))
        self.assertEqual(len({k["source_group"] for k in keys}), 1)
        self.assertNotIn("private", str(rows))
        self.assertEqual(sum(CLAIM["claim"] in str(r) for r in rows.values()), 4)
        self.assertEqual(s["corroborated_by_event"], {"authored": 1})
        self.assertEqual(s["one_sided_channels"], ["query", "speech"])
        for k in keys:
            if k["task"] == "U":
                self.assertEqual(k["origin"], "recorded_recheck")
                self.assertEqual(rows[k["id"]]["messages"][-1]["text"], OBSERVER["question"])
            if k["task"] == "P":
                self.assertEqual(
                    k["answer"]["label"], "ASK" if k["probe"] == "conflict" else "RESPOND"
                )
        with self.assertRaises(ValueError):
            load(pilot, pilot / "media", "test", FF)

    def test_corrupt_readback_never_reaches_observer(self):
        self.asr = iter(["", "", "I counted thirteen items in this box."])
        summary = self.collect("speech", 8)
        self.assertEqual(summary["status"].get("review"), 1)
        self.assertEqual(summary["total_calls"], 6)
        self.assertNotIn("Observe", self.stages)
        self.assertFalse((self.out / "pilot").exists())

    def test_query_only_uses_no_speech_services(self):
        summary = self.collect("query", 4)
        self.assertEqual(self.stages, ["Ground", "Construct", "Observe", "Resolve"])
        self.assertEqual(summary["pending_variants"], 1)

    def test_refuse_partial_budget_and_offline_has_no_requests(self):
        with self.assertRaises(ValueError):
            self.collect("speech", 7)
        args = parser().parse_args(
            ["--candidates", str(self.path), "--index-only", "--out", str(self.out)]
        )
        with patch("requests.Session.post", side_effect=AssertionError):
            self.assertEqual(run(args)["total_calls"], 0)
