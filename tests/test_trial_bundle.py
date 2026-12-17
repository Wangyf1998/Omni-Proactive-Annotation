import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from omni.trial_bundle import bundle


class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.main, self.io, self.audio = [Path(tmp.name)/n for n in ("main", "io", "audio")]
        self.first = dict(scene="S2", status="rejected", stage="fetch", video="a", dataset="test",
                          start=1, attempt_number=1, event_group_id="a", attempt_calls=0)
        self.second = dict(self.first, status="error", stage="audio", video="b", attempt_number=2,
                           event_group_id="b", prefix_mp4="clip.mp4", attempt_calls=4)
        self.write(self.main, 20, 6, [self.first, self.second])
        self.write(self.io, 26, 0, [dict(self.second, attempt_number=1, stage="extract", attempt_calls=0)])
        self.third = dict(self.second, attempt_number=1, stage="interaction", status="review",
                          p={"answer":"ASK"}, i={"options":["a","b","c","d"], "correct":1},
                          u={"answer":"test"}, feedback="<danger>", attempt_calls=8)
        self.write(self.audio, 26, 8, [self.third])

    def write(self, root, prev, n, rows):
        root.mkdir(exist_ok=True)
        (root/"clip.mp4").write_bytes(b"abcdftyp1234")
        s = dict(attempts=n, previous=prev, overall=prev+n, limit=35, screened_windows={"S2":16})
        doc = dict(summary=s, models={"critic":"test"}, human_review=False,
                   items=[dict(rows[0], attempts=rows)])
        (root/"annotations.json").write_text(json.dumps(doc), encoding="utf-8")
        (root/"audit.json").write_text(json.dumps(dict(summary=s, issues={}, http={})), encoding="utf-8")

    def test_last_record_counts_but_all_panels_render(self):
        report = bundle(self.main, self.io, self.audio)
        self.assertEqual(report, json.loads((self.main/"verification.json").read_bytes()))
        self.assertEqual([report[k] for k in ("windows","calls","remaining","overall","cumulative_remaining")],
                         [16,14,21,34,166])
        self.assertEqual(report["latest"]["candidates"], 2)
        self.assertEqual(report["latest"]["complete"], 1)
        self.assertEqual(report["latest"]["passed"], 0)
        self.assertEqual(report["scenes"]["S2"]["stages"], {"fetch":1,"interaction":1})
        self.assertEqual(report["cache_stops"], 1)
        html = (self.main/"verification.html").read_text(encoding="utf-8")
        self.assertEqual(html.count("<article hidden>"), 4)
        self.assertEqual(html.count('id="media-'), 1)
        self.assertNotIn("<danger>", html)
        self.assertIn("取片复测 · 候选 2 · 缓存保护", html)
        self.assertIn("音频复测 · 候选 2", html)
        self.assertFalse((self.io/"verification.json").exists())

    def test_two_rounds(self):
        r = bundle(self.main, self.io)
        self.assertEqual(r["latest"]["stages"], {"fetch":1,"extract":1})
        self.assertEqual(r["latest"]["complete"], 0)

    def test_audio_change_preserves_baseline_and_freezes_task(self):
        self.write(self.audio, 26, 1, [self.second])
        variant=self.audio.parent/"alternate"
        self.write(variant, 27, 8, [self.third])
        baseline=bundle(self.main, self.io, self.audio)
        with self.assertRaises(ValueError):
            bundle(self.main,self.io,self.audio,variant)
        path=variant/"annotations.json"
        doc=json.loads(path.read_bytes())
        doc["models"]["audio"]="alternate"
        path.write_text(json.dumps(doc),encoding="utf-8")
        r=bundle(self.main,self.io,self.audio,variant)
        self.assertEqual(r["latest"]["complete"],1)
        self.assertEqual(r["rounds"][-1]["audio_model"],"alternate")
        self.assertEqual(json.loads((self.main/"verification.json").read_bytes()), baseline)
        self.assertIn("alternate",(self.main/"results.html").read_text(encoding="utf-8"))
        doc["items"][0]["attempts"][0]["goal"]="changed"
        path.write_text(json.dumps(doc),encoding="utf-8")
        with self.assertRaises(ValueError):
            bundle(self.main,self.io,self.audio,variant)

    def test_mismatched_source_or_discontinuous_ledger(self):
        for previous, video in [(26, "other"), (27, "b")]:
            self.write(self.audio, previous, 8, [dict(self.third, video=video)])
            with self.assertRaises(ValueError):
                bundle(self.main, self.io, self.audio)
