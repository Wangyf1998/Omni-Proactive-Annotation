"""Offline invariants of the evidence-first pilot. All I/O uses test fixtures."""

import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

if os.name == "nt":
    # The production ledger uses Linux flock. Test its per-process behavior on Windows.
    with patch.dict(sys.modules, {"fcntl": SimpleNamespace(flock=Mock(), LOCK_EX=2)}):
        from omni import pipeline_v2 as v2
else:
    from omni import pipeline_v2 as v2


KEY = "synthetic-S1"
TASK = "single-decision-request"
HIDDEN = "hidden-history-marker"
FUTURE = "future-clip-marker"
ANSWER = "gold-answer-marker"
FEEDBACK = "literal-feedback-marker"
CHOICES = ["direct observation", "similarity", "color", "size"]
REASONS = ["correct proof", "no count", "no timing", "counterexample"]


def response(data, status=200):
    return {"status": status, "raw": json.dumps(data).encode(), "json": data}


def body(text):
    return json.loads(text.rsplit("\n输入数据\n", 1)[-1])


class EvidencePilotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.anchor = {"join": 4, "cut": 9, "trigger": None, "available": None}
        for target in (
            patch.object(v2.settings, "find_ffmpeg", return_value="test-only-ffmpeg"),
            patch.object(v2.settings, "read_pool", return_value=[{"id": KEY, "events": []}]),
            patch.object(v2, "print", create=True),
        ):
            target.start()
            self.addCleanup(target.stop)

    def batch(self, root, invoke, limit=50):
        root.mkdir(exist_ok=True)
        v2.save(root / "plan.json", {KEY: {"scene": "S1", "focus": FUTURE, "anchor": self.anchor}})
        cfg = {
            "sampling": {"max_calls": limit, "seed": "fixed"},
            "models": {s: s for s in v2.settings.STAGES},
            "paths": {"pool": "test-only", "ffmpeg": "test-only"},
        }
        job = v2.Batch(root, cfg, invoke=invoke)
        self.addCleanup(job.guard.close)
        return job

    def test_two_step_user_reply_and_changed_boundary(self):
        requests = {}
        def invoke(model, text, media):
            ip = body(text)
            if "observed_by_cut" in ip:
                requests["task"] = ip
                data = dict(task=TASK, p={"answer": "ASK"}, history="visible", evidence=ip["observed_by_cut"])
            elif "alternatives" in ip:
                requests["probe"] = ip
                data = dict(target="count",minimum="count",equivalent="alternative")
                for n,k in enumerate("ABCD"):
                    data[k] = dict(ask=CHOICES[n],why=REASONS[n])
            elif "verified_source" in ip:
                requests["minimal"] = ip
                data = dict(feedback=FEEDBACK, support="source", alt_feedback="changed", literal_fit=True)
            else:
                requests["gold"] = ip
                data = dict(u={"answer":ANSWER},feedback="do not overwrite the original")
            return response(data)

        job = self.batch(self.tmp,invoke)
        job.plan[KEY]["contract"] = dict(goal=TASK, ask="observable", slot="count", proof=HIDDEN, foils="similar")
        job.plan[KEY]["anchor"]["note"] = "rule"
        ev = [dict(time=2, fact=HIDDEN),dict(time=5,fact="visible"),dict(time=12,fact=FUTURE)]
        v2.save(job.draft(KEY,"ground"),dict(data=dict(evidence=ev)))
        full = self.tmp / "media" / "full.mp4"
        full.write_bytes(b"full")
        def cut(ff,src,j,c,dst):
            dst.write_bytes(str((j,c)).encode())
        with patch.object(job,"media",return_value=(full,100,15)), patch.object(v2.pilot,"cutmedia",side_effect=cut) as clip:
            job.run_probe(KEY)
            job.run_probe(KEY)
            self.assertEqual(clip.call_count,1)
            job.plan[KEY]["anchor"]["cut"]=8
            job.run_probe(KEY)
            self.assertEqual(clip.call_count,2)
        self.assertEqual(requests["task"]["observed_by_cut"],[ev[1]])
        self.assertNotIn(HIDDEN,str(requests["probe"]))
        self.assertNotIn(TASK,str(requests["minimal"]))
        self.assertNotIn(HIDDEN,str(requests["gold"]))
        self.assertEqual(requests["gold"]["feedback"],FEEDBACK)
        self.assertEqual(job.answer(KEY)["feedback"],FEEDBACK)
        self.assertEqual(job.get(KEY,"choices")["options"][job.get(KEY,"choices")["correct"]],CHOICES[0])

    def test_wait_does_not_gate_questions_feedback_or_review(self):
        inputs = {}

        def invoke(model, text, media):
            ip = body(text)
            if model == "task":
                if "verified_boundaries" in ip:
                    data = dict(
                        task=TASK, p={"answer": "ASK", "reason": ANSWER}, target="count",
                        evidence=[{"time": 10, "fact": FUTURE}], history="visible",
                        hidden=HIDDEN, truth=ANSWER,
                    )
                elif "target" in ip:
                    inputs["probe"] = (text, media)
                    data = dict(options=CHOICES, correct=0, why=REASONS)
                else:
                    inputs["reply"] = (text, media)
                    data = dict(feedback=FEEDBACK, u={"answer": ANSWER})
            else:
                inputs[model] = (text, media)
                data = {
                    "prefix": {"answer": "WAIT", "reason": "blind uncertainty"},
                    "inquiry": {"action": "WAIT", "valid": [], "reasons": REASONS},
                    "use": {"answer": "independent answer", "sufficient": True},
                    "judge": {"pass": False, "reason": "disagreement"},
                }[model]
            return response(data)

        job = self.batch(self.tmp, invoke)
        v2.save(job.draft(KEY, "ground"), {"data": {"truth": ANSWER, "evidence": [{"time": 10, "fact": FUTURE}]}})
        v2.save(job.draft(KEY, "selection"), {"data": {"goal": FUTURE}})
        full = self.tmp / "media" / "full.mp4"
        full.write_bytes((HIDDEN + "visible" + FUTURE).encode())

        def cut(ff, src, start, end, dest):
            self.assertEqual((src, start, end), (full, 4, 9))
            dest.write_bytes(b"visible")

        with (
            patch.object(job, "media", return_value=(full, 100, 15)),
            patch.object(v2.pilot, "cutmedia", side_effect=cut),
        ):
            job.run_probe(KEY)
        for label in ("prefix", "inquiry", "use"):
            job.evaluate(KEY, label)
        job.judge(KEY)

        self.assertEqual(body(inputs["probe"][0]), dict(task=TASK, history="visible", target="count"))
        self.assertEqual(body(inputs["reply"][0])["question"], CHOICES[0])
        self.assertEqual(body(inputs["prefix"][0]), {"task": TASK})
        choices = job.get(KEY, "choices")
        self.assertEqual(body(inputs["inquiry"][0]), dict(task=TASK, options=choices["options"]))
        for label in ("probe", "prefix", "inquiry", "use"):
            text, media = inputs[label]
            for marker in (HIDDEN, FUTURE, ANSWER):
                self.assertNotIn(marker, text)
            if label != "use":
                self.assertNotIn(FEEDBACK, text)
            if label != "probe":
                self.assertEqual(media.read_bytes(), b"visible")
                self.assertNotEqual(media, full)
        usage = body(inputs["use"][0])
        self.assertEqual((usage["question"], usage["feedback"]), (CHOICES[0], FEEDBACK))
        self.assertNotIn("options", usage)
        judge = body(inputs["judge"][0])
        self.assertEqual(judge["design"]["p"]["answer"], "ASK")
        self.assertEqual(judge["blind-prefix"]["answer"], "WAIT")
        self.assertEqual(judge["blind-inquiry"]["valid"], [])
        self.assertEqual(judge["blind-use"]["answer"], "independent answer")

    def test_shuffle_preserves_answer_and_rationale_including_on_replay(self):
        invoke = Mock(return_value=response(dict(options=CHOICES, correct=0, why=REASONS)))
        job = self.batch(self.tmp, invoke)
        v2.save(job.draft(KEY, "design"), {"data": dict(task=TASK, history="visible", target="x")})
        with patch.object(v2.random, "Random") as rng:
            rng.return_value.shuffle.side_effect = lambda a: a.__setitem__(slice(None), [2, 3, 0, 1])
            for _ in range(2):
                job.probe(KEY)
                choices = job.get(KEY, "choices")
                self.assertEqual(choices["correct"], 2)
                self.assertEqual(choices["options"][2], CHOICES[0])
                self.assertEqual(
                    dict(zip(choices["options"], choices["why"])), dict(zip(CHOICES, REASONS))
                )
                self.assertEqual(job.get(KEY, "probe")["options"], CHOICES)
        invoke.assert_called_once()

    def test_concurrent_reservations_failures_restart_and_cached_results(self):
        for budget in (50, 200):
            with self.subTest(budget=budget):
                root = self.tmp / str(budget)
                ledger = root / "requests"
                ledger.mkdir(parents=True)
                # Pre-existing reservations must count even if the job stopped mid-call.
                for n in range(1, budget - 3):
                    v2.save(ledger / f"b{n:03d}-request.json", dict(key=f"old-{n}", stage="task"))
                overlap = Barrier(4, timeout=10)

                def invoke(model, text, media):
                    n = body(text)["n"]
                    if overlap.wait() == 0:
                        raise TimeoutError("synthetic timeout")
                    return response({"n": n})

                send = Mock(side_effect=invoke)
                job = self.batch(root, send, budget)

                def launch(n):
                    try:
                        job.call(f"new-{n}", "task", "try", {"n": n})
                        return "ok", n
                    except ValueError:
                        return "failed", n
                    except RuntimeError:
                        return "blocked", n

                with ThreadPoolExecutor(max_workers=8) as pool:
                    attempts = list(pool.map(launch, range(8)))
                states = [state for state, _ in attempts]
                self.assertEqual([states.count(k) for k in ("ok", "failed", "blocked")], [3, 1, 4])
                self.assertEqual(send.call_count, 4)
                self.assertEqual(job.used, budget)
                self.assertEqual(len(list(ledger.glob("*-request.json"))), budget)
                self.assertEqual(len(list(ledger.glob("*-result.json"))), 4)
                job.guard.close()
                resumed = self.batch(root, send, budget)
                for state, n in attempts:
                    args = (f"new-{n}", "task", "try", {"n": n})
                    if state == "ok":
                        self.assertEqual(resumed.call(*args)[0], {"n": n})
                    else:
                        with self.assertRaises(RuntimeError):
                            resumed.call(*args)
                self.assertEqual(send.call_count, 4)
                self.assertEqual(resumed.used, budget)

    def test_malformed_response_charged_once_and_final_reservation_preserved(self):
        send = Mock(side_effect=[response(None), response({"ok": True}), response({"pass": True})])
        job = self.batch(self.tmp, send, 3)
        args = (KEY, "task", "probe", {"task": TASK})
        with self.assertRaises(ValueError):
            job.call(*args, reserve=1)
        accepted = job.call(*args, reserve=1)
        self.assertEqual(job.call(*args, reserve=1), accepted)
        with self.assertRaises(RuntimeError):
            job.call(KEY, "task", "another", {}, reserve=1)
        self.assertEqual(job.call(KEY, "judge", "review", {})[0], {"pass": True})
        self.assertEqual((send.call_count, job.used), (3, 3))

    def test_same_key_concurrent_cache_and_media_invalidation(self):
        start = Barrier(6, timeout=10)
        started = Event()
        release = Event()

        def invoke(model, text, media):
            started.set()
            if not release.wait(timeout=10):
                raise TimeoutError("did not release mock transport")
            return response({"clip": media.read_text(encoding="utf8")})

        send = Mock(side_effect=invoke)
        job = self.batch(self.tmp, send)
        clip = self.tmp / "media" / "clip.mp4"
        clip.write_bytes(b"first")
        args = (KEY, "prefix", "decide", {"task": TASK}, clip)

        def request(_):
            start.wait()
            return job.call(*args)

        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = pool.map(request, range(6))
            try:
                self.assertTrue(started.wait(timeout=10))
            finally:
                release.set()
            answers = list(jobs)
        self.assertEqual(answers, [({"clip": "first"}, "b001")] * 6)
        self.assertEqual((send.call_count, job.used), (1, 1))

        clip.write_bytes(b"second")
        self.assertEqual(job.call(*args), ({"clip": "second"}, "b002"))
        self.assertEqual((send.call_count, job.used), (2, 2))
