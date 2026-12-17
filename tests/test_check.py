"""Audit and view regressions. No media, API service, or credentials needed."""

import json
import tempfile
import unittest
from pathlib import Path

from omni import check, render


class TraceTest(unittest.TestCase):
    def test_hard_cap_counts_physical_attempts_including_failures(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for n in (28, 29):
                demo = dict(
                    items=[],
                    calls=n,
                    screened=3,
                    models={s: "fixture" for s in check.STAGES},
                    run_id="unit",
                )
                (root / "demo.json").write_text(json.dumps(demo), encoding="utf8")
                lines = [json.dumps(dict(id=f"stub-{i}", status=0)) for i in range(n)]
                (root / "calls.jsonl").write_text("\n".join(lines), encoding="utf8")
                self.assertEqual(any("调用上限" in e for e in check.validate(root)), n > 28)

    def test_batches_bind_by_request_id_not_position(self):
        def packed(**kwargs):
            return "fixture\n输入数据\n" + json.dumps(kwargs)

        item = dict(id="row-B", scene="S2", start=5, end=10, task="task B")
        trace = {}
        screen = packed(
            groups=[
                dict(
                    scene="S2",
                    windows=[dict(id="c0", start=5, end=10), dict(id="c1", start=5, end=10)],
                )
            ]
        )
        mapping = {"c0": "row-A", "c1": "row-B"}
        picks = {"picks": [dict(id="c1", goal="goal B")]}
        result = check._batch_result("screen", screen, picks, item, mapping, trace)
        self.assertTrue(check._compare("screen", result, item, mapping))
        self.assertEqual(trace["goal"], "goal B")
        task = packed(items=[dict(id="t0", goal="goal B"), dict(id="t1", goal="goal A")])
        response = {"items": [dict(id="t1", task="task A"), dict(id="t0", task="task B")]}
        remapped = {"t0": "row-B", "t1": "row-A"}
        task_result = check._batch_result("task", task, response, item, remapped, trace)
        self.assertTrue(check._compare("task", task_result, item))
        for ids in (["t0"], ["t0", "t0"], ["t0", "t2"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                check._batch_result(
                    "task", task, {"items": [dict(id=i) for i in ids]}, item, remapped, trace
                )
        for wrong in (
            {"t0": "row-B", "t1": "row-B"},
            {"t0": "row-A", "t1": "row-B"},
            {"t0": "row-B"},
        ):
            with self.subTest(mapping=wrong), self.assertRaises(ValueError):
                check._batch_result("task", task, response, item, wrong, trace)
        with self.assertRaises(ValueError):
            check._batch_result(
                "screen", screen, picks, item, {"c0": "row-B", "c1": "row-A"}, trace
            )

    def test_judge_can_only_confirm_the_actual_event_and_inquiry(self):
        row = dict(id="event", task="T")
        q = dict(action="ASK", valid=[3])
        result = {"pass": True, "without_feedback": "requires extra evidence"}
        item = dict(row, calls=[], media="t", prefix_mp4="p", usage_mp4="u", audit=result)
        data = {"items": [dict(id="j1", item=row, independent_inquiry=q, risks=None)]}
        prompt = "fixture\n输入数据\n" + json.dumps(data)
        raw = {"items": [dict(result, id="j1")]}
        answer = check._batch_result("judge", prompt, raw, item, {"j1": "event"}, {"inquiry": q})
        self.assertTrue(check._compare("judge", answer, item))
        with self.assertRaises(ValueError):
            check._batch_result(
                "judge", prompt, raw, item, {"j1": "event"}, {"inquiry": {"valid": [2]}}
            )
        with self.assertRaises(ValueError):
            check._batch_result(
                "judge", prompt, raw, dict(item, task="other"), {"j1": "event"}, {"inquiry": q}
            )

    def test_empty_and_missing_calls_never_count(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = dict(
                run_id="test", calls=0, screened=0, items=[], models={s: "" for s in check.STAGES}
            )
            (root / "demo.json").write_text(json.dumps(data), encoding="utf-8")
            (root / "calls.jsonl").write_text("", encoding="utf-8")
            errors = check.validate(root)
            self.assertTrue(any("screen" in e for e in errors))
            self.assertTrue(all(any(s in e for e in errors) for s in check.SCENES))
            output = render._prepare(root, data)
            self.assertFalse(output["complete"])
            self.assertEqual(output["items"], [])
            self.assertEqual(list(output["missing"]), list(check.SCENES))

    def test_failed_trace_is_hidden_and_strings_are_escaped(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model_marker = "</script><script>unexpected_marker()</script>"
            data = dict(
                run_id="test",
                calls=1,
                screened=1,
                model="obsolete-marker",
                models={s: model_marker for s in check.STAGES},
                items=[dict(id="bad-id", scene="S1", task="invalid-row-text")],
            )
            (root / "demo.json").write_text(json.dumps(data), encoding="utf-8")
            call = json.dumps({"id": "bad", "model": "blank", "stage": "screen"})
            (root / "calls.jsonl").write_text(call, encoding="utf-8")
            page = render.render(root).read_text(encoding="utf-8")
            self.assertNotIn("obsolete-marker", page)
            self.assertNotIn("invalid-row-text", page)
            self.assertNotIn(model_marker, page)
            self.assertEqual(page.count("unexpected_marker()"), len(check.STAGES))
            self.assertIn("缺项", page)

    def test_prefix_excludes_future_and_answer_keys(self):
        def packed(**values):
            return "test\n输入数据\n" + json.dumps(values)

        item = {"task": "T", "i": {"options": ["a", "b", "c", "d"], "correct": 2}}
        self.assertTrue(check._input_matches("prefix", packed(task="T"), item))
        self.assertFalse(check._input_matches("prefix", packed(task="T", feedback="X"), item))
        self.assertTrue(
            check._input_matches("inquiry", packed(task="T", options=item["i"]["options"]), item)
        )
        self.assertFalse(check._input_matches("inquiry", packed(task="T", **item["i"]), item))

    def test_shuffle_preserves_answer_and_each_distractor_explanation(self):
        result = {
            "history": "h",
            "states": [],
            "p": {"answer": "ASK"},
            "i": {
                "options": ["a", "b", "c", "d"],
                "minimum": "m",
                "test": "criterion",
                "equivalent": "paraphrase",
                "correct": 0,
                "why": ["A", "B", "C", "D"],
                "target": "t",
            },
        }
        row = {
            **result,
            "i": {
                "options": ["d", "a", "b", "c"],
                "minimum": "m",
                "test": "criterion",
                "equivalent": "paraphrase",
                "correct": 1,
                "why": ["D", "A", "B", "C"],
                "target": "t",
            },
        }
        self.assertTrue(check._compare("prefix", result, row))
        self.assertFalse(check._compare("inquiry", dict(action="ASK", valid=[1, 2]), row))
        row["i"]["why"][0] = "changed"
        self.assertFalse(check._compare("prefix", result, row))


if __name__ == "__main__":
    unittest.main()
