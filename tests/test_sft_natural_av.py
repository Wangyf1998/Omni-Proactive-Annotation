"""Offline tests for source-event recall and the deployed SFT prompt contracts."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

HAS_DEPS = all(importlib.util.find_spec(n) for n in ("langgraph", "ijson", "langdetect"))
if HAS_DEPS:
    from omni.sft.language import english
    from omni.sft.raw.mining import proposals
    from omni.sft.raw.pipeline import select
    from omni.sft.raw.sources import Event, Recording, ordered
    from omni.sft.workflow import Workflow


def mine(*events, dataset="holoassist"):
    return proposals(Recording(dataset, "clip", ordered(events), 45), None)


@unittest.skipUnless(HAS_DEPS, "requires SFT extras")
class NaturalAVTests(unittest.TestCase):
    def test_readback_with_elliptical_subject_and_transcript_punctuation(self):
        for words in ('Still says "please, wait". So...', "It says here, tap to start.",
                      "The start menu came up."):
            with self.subTest(words=words):
                (item,) = mine(Event(1, 15, 17, words, "speech", "operator"))
                self.assertEqual(item.rule, "operator_readback")
        for words in ("He says hello.", "Does it say ready?", "The screen is here."):
            self.assertFalse(mine(Event(1, 15, 17, words, "speech", "operator")))

    def test_spontaneous_readback_is_held_out(self):
        reading = Event(2, 15, 17, "The screen says E42.", "speech", "operator")
        (item,) = mine(Event(1, 11, 12, "hold printer"), reading)
        self.assertEqual((item.case.scene, item.rule), ("S2", "operator_readback"))
        self.assertLess(item.case.files["prefix"].range_s[1], reading.start)
        self.assertTrue(item.case.files["supplement"].covers([reading.start, reading.end]))
        request = Event(3, 12, 14, "What do you see on the screen?", "speech", "instructor")
        (explicit,) = mine(request, reading)
        self.assertEqual(explicit.rule, "request_then_readback")
        self.assertFalse(mine(Event(4, 15, 17, "The screen says E42?", "speech", "operator")))
        self.assertFalse(mine(Event(5, 15, 17, "The screen says E42.", "speech", "instructor")))

    def test_actuation_and_result_survive_as_distinct_anchors(self):
        control = Event(1, 11, 12, "toggle switch")
        for event in (
            Event(2, 11.6, 16, "motor_humming", "sound"),
            Event(3, 12.6, 15, "I heard a beep.", "speech", "operator"),
        ):
            with self.subTest(result=event.id):
                (item,) = mine(control, event)
                self.assertEqual((item.case.scene, item.rule), ("S3", "check_with_response"))
                self.assertEqual(item.anchors, [1, event.id])
                self.assertLess(item.case.files["prefix"].range_s[1], control.start)
                self.assertTrue(item.case.files["supplement"].covers([control.start, event.end]))
                self.assertEqual([e["id"] for e in item.brief()["events"]], [1, event.id])

    def test_response_cannot_stand_alone_or_cross_repair(self):
        control = Event(1, 11, 12, "toggle switch")
        tone = Event(2, 13.2, 14, "beep", "sound")
        self.assertFalse(mine(control))
        self.assertFalse(mine(tone))
        self.assertFalse(mine(control, Event(3, 12.2, 13, "repair switch"), tone))
        self.assertFalse(mine(control, Event(4, 11.2, 13, "background music", "sound")))
        self.assertFalse(mine(control, Event(5, 9, 10, "beep", "sound")))
        self.assertFalse(mine(control, Event(6, 12, 13, "Did it beep?", "speech", "operator")))

    def test_context_preserves_nearby_speech_and_sound_in_dense_index(self):
        dense = [Event(i, 12 + i / 100, 12.1 + i / 100, "hold panel") for i in range(90)]
        (item,) = mine(
            *dense,
            Event(91, 10, 11, "alarm", "sound"),
            Event(92, 11, 12, "The printer stopped.", "speech", "operator"),
            Event(93, 13.2, 14, "show display"),
        )
        for events, limit in ((item.case.events, 60), (item.brief()["events"], 14)):
            self.assertEqual(len(events), limit)
            self.assertTrue({91, 92, 93}.issubset({e["id"] for e in events}))
            self.assertEqual(events, sorted(events, key=lambda row: row["start_s"]))

    def test_both_prompt_sets_preserve_selection_and_interaction_contracts(self):
        (item,) = mine(Event(1, 11, 12, "toggle switch"), Event(2, 12, 13, "beep", "sound"))
        root = Path(__file__).resolve().parents[1] / "omni" / "sft" / "prompts"
        for lang in ("en", "zh"):
            with self.subTest(language=lang), tempfile.TemporaryDirectory() as folder:
                prompts = root / lang
                miner = (prompts / "miner.txt").read_text("utf-8")
                if lang == "en":
                    english([miner], "miner")
                fake = SimpleNamespace(
                    routes={"miner": SimpleNamespace(identity=lambda: {})},
                    generate=Mock(return_value={"selected": [item.case.id]}),
                )
                keep, _ = select([item], fake, miner, Path(folder), lang)
                self.assertEqual(keep, {item.case.id})
                fake.generate.assert_called_once()
                role, instruction, payload, media = fake.generate.call_args.args
                self.assertEqual((role, instruction, media), ("miner", miner, []))
                self.assertIn("verb=sound", instruction)
                self.assertEqual(json.loads(payload)["candidates"][0]["events"][-1]["obj"], "beep")
                flow = Workflow(None, Path(folder), language=lang)
                for role in ("evidence", "interaction"):
                    expected = (prompts / f"{role}.txt").read_text("utf-8")
                    self.assertEqual(flow.prompts[role], expected)
                self.assertIn("limits", flow.prompts["evidence"])
                for field in ("visible_ids", "held_out_ids", "query_anchor_ids", "support_ids"):
                    self.assertIn(field, flow.prompts["interaction"])
