"""Synthetic only. The comparator consumes JSON and does not read media or model logs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from omni.trial_compare import compare, summarize


class CompareTests(TestCase):
    def setUp(self):
        self.private = "Hidden-marker<script>alert(1)</script>"
        self.previous = dict(summary={"attempts": 7, "passed": 0, "limit": 24}, items=[
            dict(scene="S1", status="rejected", stage="timeline", media=self.private),
            dict(scene="S4", status="rejected", stage="mine"),
        ])
        complete = dict(status="review", stage="interaction", timeline={}, visible_history={},
                        p={"answer":self.private}, i={"options":[self.private]}, u={"answer":self.private})
        early = dict(status="rejected", stage="gap")
        valid = dict(complete, status="pending", stage="complete")
        self.current = dict(summary={"attempts": 29, "limit": 36}, items=[
            dict(valid, scene="S1", scene_calls=17, attempts=[early, valid],
                 mining=[dict(windows=12, picks=3, eligible=2, invalid=0, too_short=1, unknown=1)]),
            dict(complete, scene="S2", scene_calls=10, attempts=[complete],
                 mining=[dict(windows=15, picks=2, eligible=1, invalid=1, too_short=0, unknown=0)]),
            dict(scene="S4", status="rejected", stage="mine", scene_calls=2, attempts=[],
                 mining=[dict(windows=5, picks=0, eligible=0, invalid=0, too_short=0, unknown=0)]*2),
        ])

    def test_legacy_has_no_candidate_denominator(self):
        old = summarize(self.previous)
        self.assertIsNone(old["mining"])
        self.assertIsNone(old["candidates"])
        self.assertIsNone(old["scenes"]["S1"]["calls"])
        self.assertEqual(old["api_calls"], 7)
        self.assertEqual(old["selected"]["n"], 2)
        self.assertEqual(old["selected"]["fields"]["media"], 1)

    def test_complete_disputed_counts_once_and_empty_scenes_have_no_attempts(self):
        new = summarize(self.current)
        self.assertEqual(new["selected"]["complete"], 2)
        self.assertEqual(new["selected"]["passed"], 1)
        self.assertEqual(new["candidates"]["n"], 3)
        self.assertEqual(new["candidates"]["complete"], 2)
        self.assertEqual(new["candidates"]["passed"], 1)
        self.assertEqual(new["candidates"]["terminal_stages"], {"gap":1, "complete":1, "interaction":1})
        self.assertEqual(new["scenes"]["S4"]["candidates"]["n"], 0)
        self.assertEqual(new["scenes"]["S4"]["mining"]["windows"], 10)
        self.assertEqual(new["mining"]["windows"], 37)
        self.assertEqual(new["mining"]["eligible"], 3)

    def test_no_estimate_for_partial_log(self):
        self.current["items"][2].pop("attempts")
        self.current["items"][1]["mining"][0].pop("picks")
        new = summarize(self.current)
        self.assertIsNone(new["candidates"])
        self.assertIsNone(new["mining"]["picks"])
        self.assertEqual(new["mining"]["windows"], 37)

    def test_offline_exports_never_echo_input_text(self):
        self.current["items"][2].update(stage=self.private, status=self.private, goal=self.private)
        with TemporaryDirectory() as tmp:
            old, new = Path(tmp)/"old", Path(tmp)/"new"
            for folder, data in ((old,self.previous),(new,self.current)):
                folder.mkdir()
                (folder/"annotations.json").write_text(json.dumps(data), encoding="utf-8")
            result = compare(old,new)
            self.assertEqual(len(list(old.iterdir())),1)
            self.assertEqual(len(list(new.iterdir())),3)
            plain = (new/"comparison.json").read_text(encoding="utf-8")
            html = (new/"comparison.html").read_text(encoding="utf-8")
            self.assertEqual(json.loads(plain), result)
            self.assertNotIn(self.private, plain+html)
            self.assertNotIn("http://", html)
            self.assertNotIn("https://", html)
            self.assertNotIn("<script", html)
            for label in ("三题齐全","自动通过","全部候选尝试","确定时刻","本轮"):
                self.assertIn(label,html)

    def test_duplicate_scene_fails_closed(self):
        self.previous["items"].append(dict(self.previous["items"][0]))
        with self.assertRaises(ValueError):
            summarize(self.previous)
