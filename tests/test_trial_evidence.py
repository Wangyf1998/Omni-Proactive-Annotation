"""Synthetic observations and mocked localization only. No media or network I/O."""
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from omni.trial_clock import validate_anchors
from omni.trial_evidence import guard_quarantine, localize, normalize, public_table, resolve_anchors


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.index = [dict(id="source-marker", start=2, end=4, text="private-index")]
        self.observations = [
            dict(source_event="source-marker", match="exact", start=2.1, end=3.9,
                 modality="video", fact="setup", id="model-id", evidence_ready=1),
            dict(source_event="source-marker", match="detail", start=2.5, end=3.5,
                 modality="audio", fact="click"),
            dict(match="extra", start=8, end=9, modality="speech", fact="check"),
            dict(match="extra", start=10, end=12, modality="video", fact="result"),
        ]
        self.ev = normalize(dict(evidence=self.observations), self.index, 15)
        self.anchors = dict(join_after=None, context=["EV_001"], truth=["EV_004"],
                            trigger="EV_003", available="EV_004", deadline=None, first_leak=None)
        self.gap = dict(goal="goal-marker", slot="slot-marker", method="method-marker",
                        anchors=self.anchors)
        self.log = []
        self.call = Mock()
        cut = patch("omni.trial_evidence.pilot.cutmedia")
        self.cut = cut.start()
        self.addCleanup(cut.stop)

    def test_normalization_and_projection(self):
        self.assertEqual([e["id"] for e in self.ev], ["EV_001", "EV_002", "EV_003", "EV_004"])
        self.assertEqual([(e["start"], e["end"], e["time_source"]) for e in self.ev[:2]],
                         [(2, 4, "source"), (2.5, 3.5, "observation")])
        self.assertEqual([e["source_event_ids"] for e in self.ev],
                         [["source-marker"], ["source-marker"], [], []])
        self.assertFalse(any("evidence_ready" in e for e in self.ev))
        visible = public_table(self.ev)
        for e in visible:
            self.assertEqual(set(e), {"id", "start", "end", "modality", "fact"})
        for marker in ("source-marker", "model-id", "private-index"):
            self.assertNotIn(marker, json.dumps(visible))

    def test_bad_source_or_invalid_detail_not_repaired_by_guessing(self):
        for change, sources in [
            (dict(source_event="missing"), self.index),
            ({}, [dict(self.index[0], clipped=True)]),
            (dict(start=5, end=7), self.index),
            (dict(match="detail", end=16), self.index),
            (dict(match="extra", start=-1), self.index),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                normalize(dict(evidence=[dict(self.observations[0], **change)]), sources, 15)

    def test_quarantine_preserves_ids_and_never_promotes_partial_matches(self):
        index = [dict(self.index[0], start=0, clipped=True)]
        raw = dict(evidence=self.observations)
        with self.assertRaises(ValueError):
            normalize(raw, index, 15)  # Historical replay requires one-to-one rows.
        kept = normalize(raw, index, 15, quarantine=self.log)
        self.assertEqual(kept, self.ev[1:])
        self.assertEqual(len(self.log), 1)
        entry = self.log[0]
        self.assertEqual(entry["step"], "quarantine_clipped_exact")
        self.assertFalse(entry["accepted"])
        self.assertEqual(entry["observation_id"], "EV_001")
        self.assertEqual(entry["source_event"], "source-marker")
        self.assertNotIn("setup", json.dumps([public_table(kept), self.log]))
        self.assertEqual(raw["evidence"][0]["match"], "exact")
        # The isolated ID cannot be used for context or as the second conflict signal.
        with self.assertRaises(ValueError):
            validate_anchors("S2", kept, self.anchors)
        with self.assertRaises(ValueError):
            validate_anchors("S4", kept, dict(self.anchors, context=["EV_001", "EV_002"]))
        validate_anchors("S2", kept, dict(self.anchors, context=["EV_002"]))

    def test_quarantine_does_not_hide_other_errors_or_yield_empty_evidence(self):
        clipped = dict(self.index[0], id="partial", clipped=True)
        index = self.index + [clipped]
        partial = dict(self.observations[0], source_event="partial", start=None, end=None)
        with self.assertRaises(ValueError):
            normalize(dict(evidence=[partial, partial]), index, 15, quarantine=self.log)
        self.assertEqual([e["observation_id"] for e in self.log], ["EV_001", "EV_002"])
        for bad in (dict(partial, source_event="unknown"), dict(partial, modality="invalid"),
                    dict(partial, start=7, end=9), dict(partial, match="detail"),
                    dict(partial, match="extra", start=8, end=16)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize(dict(evidence=[partial, self.observations[0], bad]), index, 15, quarantine=[])

    def test_quarantined_speech_can_block_but_never_set_a_boundary(self):
        index = [dict(self.index[0], end=15, clipped=True)]
        speech = dict(self.observations[0], modality="speech", start=1.5)
        normalize(dict(evidence=[speech, self.observations[2]]), index, 15, quarantine=self.log)
        self.log.append({"step": "locate"})
        for ts in [dict(join=1.75, cut=15), dict(join=0, cut=12)]:
            with self.assertRaises(ValueError):
                guard_quarantine(ts, self.log)
        ts = dict(join=0, cut=1.5)
        guard_quarantine(ts, self.log)
        self.assertEqual(ts, {"join": 0, "cut": 1.5})

    def repair(self, response):
        broken = dict(self.anchors, context=["EV_001", "source-marker"], trigger="bad-trigger")
        self.call.return_value = response
        return resolve_anchors("S2", self.ev, dict(self.gap, anchors=broken), self.call, self.log)

    def test_repair_sees_only_redacted_table_and_invalid_positions(self):
        self.assertEqual(resolve_anchors("S2", self.ev, self.gap, self.call, self.log), self.anchors)
        self.call.assert_not_called()
        fixed = dict(self.anchors, context=["EV_001", "EV_002"])
        self.assertEqual(self.repair({"anchors":fixed}), fixed)
        self.call.assert_called_once()
        role, step, _, payload = self.call.call_args.args
        self.assertEqual((role, step), ("constructor", "anchor_repair"))
        self.assertEqual(payload["frozen"], dict(self.anchors, context=["EV_001", "?"], trigger="?"))
        self.assertEqual(payload["evidence"], public_table(self.ev))
        self.assertTrue(self.log[0]["accepted"])
        for marker in ("source-marker", "bad-trigger"):
            self.assertNotIn(marker, json.dumps([payload, self.log]))

    def test_repair_rejects_edits_to_frozen_references_and_constraints(self):
        fixed = dict(self.anchors, context=["EV_001", "EV_002"])
        for change in [dict(context=["EV_002", "EV_001"]), dict(context=["EV_001"]),
                       dict(available="EV_002"), dict(deadline="EV_003"),
                       dict(context=["EV_001", "EV_999"]), dict(trigger=None)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.repair({"anchors":dict(fixed, **change)})
            self.assertFalse(self.log[-1]["accepted"])
        with self.assertRaises(ValueError):
            self.repair({"insufficient":True})

    def test_unwrap_single_id_or_request_missing_context_without_guessing(self):
        a = dict(self.anchors, trigger=["EV_003"], available=["EV_004"], truth="EV_004")
        result = resolve_anchors("S2", self.ev, dict(self.gap, anchors=a), self.call, self.log)
        self.assertEqual(result, self.anchors)
        self.call.assert_not_called()
        self.call.return_value = dict(insufficient=True)
        with self.assertRaises(ValueError):
            resolve_anchors("S2", self.ev, dict(self.gap, anchors=dict(a,context=[])), self.call, self.log)
        self.assertEqual(self.call.call_args.args[-1]["frozen"]["context"], ["?"])
        self.call.assert_called_once()

    def assign_times(self, end_ids=()):
        localize(self.ev, self.anchors, dict(self.gap, ready_at_end=list(end_ids)),
                 self.call, Path("synthetic.mp4"), "dummy-ffmpeg", 15, self.log)

    def test_only_confirmed_completion_keys_get_ready_without_a_request(self):
        self.assign_times(e["id"] for e in self.ev)
        self.call.assert_not_called()
        self.cut.assert_not_called()
        self.assertEqual([e.get("evidence_ready") for e in self.ev], [4, None, None, 12])
        self.assertTrue(all("evidence_ready" not in e for e in self.ev[1:3]))
        self.assertEqual(self.ev[0]["ready_source"], "completion")

    def test_local_offset_and_one_retry_for_unresolved_keys_only(self):
        def reply(role, step, instruction, inputs, media):
            self.assertEqual(role, "extractor")
            self.assertEqual(media, Path("synthetic-" + step + ".mp4"))
            self.assertEqual(set(inputs), {"events"})
            for marker in ("source-marker", "goal-marker", "slot-marker", "method-marker"):
                self.assertNotIn(marker, json.dumps(inputs))
            events = inputs["events"]
            if step == "locate":
                self.assertEqual([e["id"] for e in events], ["EV_001", "EV_004"])
                return {"ready":{"EV_001":events[0]["start"] + .25, "EV_004":events[1]["end"] + .1}}
            self.assertEqual(step, "locate_repair")
            self.assertEqual([e["id"] for e in events], ["EV_004"])
            # An extraneous ID in the retry must not overwrite an accepted time.
            return {"ready":{"EV_001":0, "EV_004":events[0]["start"] + .5}}

        self.call.side_effect = reply
        self.assign_times()
        self.assertEqual(self.call.call_count, 2)
        self.assertEqual(self.cut.call_count, 2)
        self.assertGreater(self.log[1]["offset"], self.log[0]["offset"])
        self.assertEqual([r["unresolved"] for r in self.log], [["EV_004"], []])
        self.assertEqual([e.get("evidence_ready") for e in self.ev], [2.25, None, None, 10.5])
        self.assertEqual(self.ev[0]["ready_source"], "locate")
        self.assertEqual(self.ev[3]["ready_source"], "locate_repair")

    def test_unverified_facts_stop_immediately(self):
        self.call.return_value = {"insufficient":True}
        with self.assertRaises(ValueError):
            self.assign_times(["EV_001"])
        self.call.assert_called_once()
        self.assertNotIn("evidence_ready", self.ev[3])

    def test_unresolved_or_out_of_interval_times_rejected(self):
        for t in [None, True, float("nan"), -1, 0, 50]:
            self.call.reset_mock()
            self.call.return_value = {"ready":{"EV_004":t}}
            with self.subTest(t=t), self.assertRaises(ValueError):
                self.assign_times(["EV_001"])
            self.assertEqual(self.call.call_count, 2)
            self.assertNotIn("evidence_ready", self.ev[3])
