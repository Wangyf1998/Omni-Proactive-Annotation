"""Synthetic evidence only. No files, providers, or media needed."""

import unittest

from omni.trial_clock import REACTION_SECONDS, key_ids, timeline, validate_anchors


def event(key, start, end, ready=None, kind="video"):
    return dict(id=key, start=start, end=end, evidence_ready=end if ready is None else ready,
                modality=kind, fact="synthetic")


class ClockTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            event("history", 0, 1), event("merge", 1, 3),
            event("context", 4, 6), event("other", 6, 7, kind="audio"),
            event("request", 10, 12, kind="speech"), event("proof", 13, 15, 14.5),
            event("next", 16, 17),
        ]
        self.s1 = dict(join_after="merge", context=["context"], truth=["history"],
                       trigger=None, available=None, deadline="next", first_leak=None)
        self.s2 = dict(self.s1, join_after=None, trigger="request", available="proof",
                       truth=["proof"])

    def test_s1_hidden_and_optional_confirmation(self):
        t = timeline("S1", self.events, self.s1, 20)
        self.assertLess(3, t["join"])
        self.assertLess(t["join"], 4)
        self.assertLess(6, t["cut"])
        self.assertLess(t["cut"], 16)
        self.assertIsNone(t["trigger"])
        self.assertIsNone(t["available"])
        a = dict(self.s1, trigger="request", available="proof")
        self.assertEqual(timeline("S1", self.events, a, 20)["available"], 14.5)

    def test_s1_rejects_unhidden_truth_or_hidden_context(self):
        for changed in [dict(join_after=None), dict(truth=["other"]), dict(context=["merge"])]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                timeline("S1", self.events, dict(self.s1, **changed), 20)

    def test_s2_uses_evidence_ready_and_trigger_start(self):
        t = timeline("S2", self.events, self.s2, 20)
        self.assertEqual(t["join"], 0)
        self.assertEqual(t["trigger"], 10)
        self.assertEqual(t["available"], 14.5)
        self.assertGreaterEqual(t["trigger"] - t["cut"], REACTION_SECONDS)
        # A continuing visual observation is already usable before its end.
        events = self.events + [event("long", 3, 11, 5)]
        t = timeline("S2", events, dict(self.s2, context=["long"]), 20)
        self.assertTrue(5 < t["cut"] < 10)

    def test_s3_operation_must_finish(self):
        events = self.events + [event("complete", 4, 7, 5), event("late", 5, 10, 6)]
        t = timeline("S3", events, dict(self.s2, context=["complete"]), 20)
        self.assertGreater(t["cut"], 7)
        with self.assertRaises(ValueError):
            timeline("S3", events, dict(self.s2, context=["late"]), 20)

    def test_s4_uses_both_distinct_signals(self):
        t = timeline("S4", self.events, dict(self.s2, context=["other", "context"]), 20)
        self.assertTrue(7 < t["cut"] < 10)
        for signals in [["context"], ["context", "context"], ["other", "proof"]]:
            with self.subTest(signals=signals), self.assertRaises(ValueError):
                timeline("S4", self.events, dict(self.s2, context=signals), 20)

    def test_overlapping_speech_and_permutation(self):
        events = self.events + [event("join", 2, 3.7, kind="speech"),
                                event("talk", 5, 7, kind="speech"),
                                event("reply", 6, 8, kind="speech")]
        t = timeline("S1", events, self.s1, 20)
        self.assertGreaterEqual(t["join"], 3.7)
        self.assertGreaterEqual(t["cut"], 8)
        self.assertEqual(t, timeline("S1", events[::-1], self.s1, 20))
        events.append(event("too_long", 7, 10, kind="speech"))
        with self.assertRaises(ValueError):
            timeline("S2", events, self.s2, 20)

    def test_deadline_or_leak_removes_reaction_window(self):
        events = self.events + [event("early", 6.4, 7)]
        for k in ("first_leak", "deadline", "trigger"):
            with self.subTest(key=k), self.assertRaises(ValueError):
                timeline("S2", events, dict(self.s2, **{k: "early"}), 20)

    def test_input_validation(self):
        for invalid in [None, True, float("inf"), float("nan"), -1, 0, 5, "20"]:
            with self.subTest(duration=invalid), self.assertRaises(ValueError):
                timeline("S2", self.events, self.s2, invalid)
        for item in [None, {}, event("other", 1, 2), event("", 1, 2),
                     event("x", True, 5), event("x", 1, 21), event("x", -1, 5),
                     event("x", 3, 2), event("x", 2, 3, kind="other")]:
            with self.subTest(event=item), self.assertRaises(ValueError):
                timeline("S2", self.events + [item], self.s2, 20)

    def test_ready_only_for_decision_evidence(self):
        self.assertEqual(key_ids(self.s1), {"history", "context"})
        self.assertEqual(key_ids(self.s2), {"proof", "context"})
        self.assertEqual(key_ids(dict(self.s1, available="proof")), {"history", "context", "proof"})
        for sc, anchors in [("S1", self.s1), ("S2", self.s2)]:
            expected = timeline(sc, self.events, anchors, 20)
            sparse = [e.copy() for e in self.events]
            for e in sparse:
                if e["id"] not in key_ids(anchors):
                    del e["evidence_ready"]
            self.assertEqual(timeline(sc, sparse, anchors, 20), expected)
            sparse.append(event("nonkey", 2, 3, 1))
            self.assertEqual(timeline(sc, sparse, anchors, 20), expected)
            self.assertNotIn("evidence_ready", sparse[1])

    def test_invalid_ready_rejected_on_each_required_role(self):
        a = dict(self.s1, available="proof", trigger="request")
        for field, idx in [("truth", 0), ("context", 2), ("available", 5)]:
            for bad in [None, True, float("nan"), float("inf"), -1, "0",
                        self.events[idx]["start"] - .1, self.events[idx]["end"] + .1]:
                broken = [e.copy() for e in self.events]
                if bad is None:
                    del broken[idx]["evidence_ready"]
                else:
                    broken[idx]["evidence_ready"] = bad
                with self.subTest(field=field, bad=bad), self.assertRaisesRegex(ValueError, field):
                    timeline("S1", broken, a, 20)

    def test_unanchored_speech_still_prevents_cut(self):
        talk = event("talk", 5, 11, kind="speech")
        del talk["evidence_ready"]
        with self.assertRaisesRegex(ValueError, "reaction time"):
            timeline("S2", self.events + [talk], self.s2, 20)

    def test_precise_reaction_margin(self):
        for end, expected in [(7.000, False), (7.0009, False), (7.001, True)]:
            a = dict(self.s2, deadline="limit")
            events = self.events + [event("limit", end, 8)]
            if expected:
                self.assertEqual(timeline("S2", events, a, 20)["cut"], 6.001)
            else:
                with self.assertRaises(ValueError):
                    timeline("S2", events, a, 20)
        events = self.events + [event("partial", 5, 6.0002)]
        self.assertEqual(timeline("S2", events, dict(self.s2, context=["partial"]), 20)["cut"], 6.002)

    def test_structural_validation_before_localization(self):
        table = [{"id": e["id"]} for e in self.events]
        self.assertIsNone(validate_anchors("S1", table, self.s1))
        self.assertIsNone(validate_anchors("S2", table, self.s2))
        with self.assertRaisesRegex(ValueError, "context"):
            validate_anchors("S4", table, self.s2)
        with self.assertRaisesRegex(ValueError, "join_after"):
            validate_anchors("S1", table, self.s2)
        with self.assertRaisesRegex(ValueError, "available"):
            validate_anchors("S2", table, dict(self.s2, available=None))
        for name, value in self.s2.items():
            if name == "join_after":
                continue
            a = dict(self.s2, **{name: ["untrusted"] if isinstance(value, list) else "untrusted"})
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, name) as caught:
                validate_anchors("S2", table, a)
            self.assertNotIn("untrusted", str(caught.exception))

    def test_malformed_anchor_types(self):
        for invalid in [None, [], {}, dict(self.s2, context=[{}]), dict(self.s2, truth=[True]),
                        dict(self.s2, truth=[" item"]), dict(self.s2, truth=[""]),
                        dict(self.s2, context=["x", "x"]), dict(self.s2, deadline=[]),
                        dict(self.s2, available=0), dict(self.s2, extra="untrusted")]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                key_ids(invalid)

    def test_anchor_validation(self):
        for changed in [dict(context="context"), dict(context=[]), dict(truth=["other"]),
                        dict(truth=[{}]), dict(truth=[]), dict(available="context"),
                        dict(trigger=None), dict(available=None), dict(first_leak="absent"),
                        dict(join_after="history"), dict(cut=2.5), dict(deadline=9)]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                timeline("S2", self.events, dict(self.s2, **changed), 20)
        with self.assertRaises(ValueError):
            timeline("S5", self.events, self.s2, 20)
