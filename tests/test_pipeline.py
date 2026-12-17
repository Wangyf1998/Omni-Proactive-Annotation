"""Network-free routing tests. Test-only replies and media never leave a temporary directory."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from omni import check, pilot, render

STAGES = ("screen", "task", "verify", "prefix", "inquiry", "use", "judge")
SCENES = ("S1", "S2", "S3", "S4")
ROUTES = {s: f"unit-test-{s}" for s in STAGES}
FFMPEG = os.getenv("FFMPEG") or shutil.which("ffmpeg")
HIDDEN = "private-history-marker"
FUTURE = "private-feedback-marker"


class VerifyPromptTests(unittest.TestCase):
    def test_scene_and_join(self):
        for scene in SCENES:
            with self.subTest(scene=scene):
                text = pilot.prompt("verify", {"seconds": 18}, scene)
                self.assertIn(f'"scene":"{scene}"', text)
                self.assertNotIn("S1/S2/S3/S4", text)
                self.assertEqual('"join":0' in text, scene != "S1")
                self.assertIn("cut < available", text)
                self.assertEqual(json.loads(text.split("\n输入数据\n")[-1]), {"seconds": 18})


def record(scene):
    return dict(
        id="test-" + scene,
        source=dict(dataset="holo", video="test-source-" + scene),
        stratum=scene,
        start=10,
        anchor=12.5,
        end=14,
        events=[
            [10, 10.5, "action", "fixture-" + scene],
            [13, 13.5, "operator", "source-only-marker"],
        ],
    )


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reply(stage, data, reject):
    """Opaque markers exercise the protocol, not the semantic quality of any label."""
    if stage == "screen":
        return dict(
            picks=[
                dict(id=w["id"], goal="unit-goal", basis="unit-basis", risk="unit-risk")
                for g in data["groups"]
                for w in g["windows"][:3]
            ],
            rejection_summary="none",
        )
    if stage == "task":
        return {
            "items": [
                dict(id=w["id"], task="unit-task", deliverable="unit-delivery", timing="unit-time")
                for w in reversed(data["items"])
            ]
        }
    if stage == "verify":
        scene = data["index"][0][3].split("-")[-1]
        return dict(
            ok=True,
            scene=scene,
            join=1 if scene == "S1" else 0,
            cut=2.5,
            truth="unit-truth",
            hidden=HIDDEN,
            feedback=FUTURE,
            origin="recorded_requested",
            available=3.5,
            risks="unit-risks",
            evidence=[
                dict(time=0.25, kind="video", fact="unit-early"),
                dict(time=1.25, kind="audio", fact="unit-a"),
                dict(time=2, kind="video", fact="unit-b"),
                dict(time=3.5, kind="both", fact="unit-check"),
            ],
        )
    if stage == "prefix":
        return dict(
            history="unit-history",
            p=dict(answer="ASK", reason="unit-reason"),
            states=[dict(state="x", output="a"), dict(state="y", output="b")],
            i=dict(
                options=["target?", "x?", "y?", "z?"],
                correct=0,
                why=["yes", "no-x", "no-y", "no-z"],
                target="unit-target",
                minimum="unit-min",
                test="unit-pass",
                equivalent="unit-equiv",
            ),
        )
    if stage == "inquiry":
        valid = [data["options"].index("target?")]
        return dict(action="ASK", valid=[0, 1] if reject else valid, reasons=["unit-reason"] * 4)
    if stage == "use":
        return dict(
            sufficient=True, answer="unit-answer", rubric=["unit-point"], delta="unit-delta"
        )
    if stage == "judge":
        return {
            "items": [
                {
                    "id": w["id"],
                    "pass": True,
                    "reason": "unit-reason",
                    "without_feedback": "unit-missing",
                    "failure": None,
                }
                for w in reversed(data["items"])
            ]
        }
    raise AssertionError("Unknown test route")


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="omni-unittest-")
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.run_dir = self.work / "unit-run"
        self.requests = []
        self.reject = False
        self.omit_conflict = False
        self.use_ffmpeg = False
        network = patch("socket.socket.connect", side_effect=AssertionError("No network in tests"))
        network.start()
        self.addCleanup(network.stop)

    def invoke(self, model, text, media=None):
        self.assertIn(model, ROUTES.values())
        stage = next(k for k, v in ROUTES.items() if v == model)
        payload = json.loads(text.rsplit("\n输入数据\n", 1)[-1])
        media_hash = hashlib.sha256(Path(media).read_bytes()).hexdigest() if media else None
        self.requests.append((stage, payload, media_hash))
        if stage in ("prefix", "inquiry"):
            for marker in (HIDDEN, FUTURE, "unit-truth", "source-only-marker", "test-source-"):
                self.assertNotIn(marker, text)
            keys = {"task"} if stage == "prefix" else {"task", "options"}
            self.assertEqual(set(payload), keys)
        if stage == "use":
            self.assertEqual(payload["question"], "target?")
            self.assertEqual(payload["feedback"], FUTURE)
            self.assertNotIn(HIDDEN, text)
        self.assertEqual(bool(media_hash), stage in ("verify", "prefix", "inquiry", "use"))
        body = reply(stage, payload, self.reject)
        if stage == "verify" and self.omit_conflict:
            body["evidence"] = [body["evidence"][1], body["evidence"][-1]]
        cid = "test-only-" + str(len(self.requests))
        wire = dict(
            id=cid,
            model=model,
            choices=[
                dict(message=dict(role="assistant", content=json.dumps(body)), finish_reason="stop")
            ],
        )
        return dict(json=body, raw=json.dumps(wire).encode(), provider_id=cid, status=200, usage={})

    def fetch(self, source, start, end, out, **kwargs):
        self.assertEqual((start, end), (10, 14))
        if self.use_ffmpeg:
            frequency = 440 + 30 * int(source["video"][-1])
            subprocess.run(
                [
                    FFMPEG,
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=96x64:r=25:d=4",
                    "-f",
                    "lavfi",
                    "-i",
                    f"sine=f={frequency}:r=48000:d=4",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    str(out),
                ],
                check=True,
                timeout=30,
            )
        else:
            out.write_bytes(source["video"].encode())
        return dict(
            **source,
            near_silent=False,
            start_s=start,
            end_s=end,
            duration_s=4,
            audio_duration_s=4,
            video_frames=100,
            audio_samples=192000,
            video_codec="h264",
            audio_codec="aac",
            fps=25,
            audio_hz=48000,
            sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        )

    def execute(self, scenes=SCENES, cap=28, *, workers=1, records=None):
        runner = pilot.Pilot(self.run_dir, dict(ROUTES), self.invoke, FFMPEG or "unused", cap)
        if records is None:
            records = [record(s) for s in scenes]
        with patch.object(pilot, "fetch_clip", self.fetch):
            if self.use_ffmpeg:
                return runner.run(records, work=self.work, workers=workers)

            def cut(ff, src, a, b, dst):
                dst.write_bytes(src.read_bytes() + f"[{a},{b})".encode())

            with patch.object(pilot, "cutmedia", cut):
                return runner.run(records, work=self.work, workers=workers)

    def test_concurrent_candidates_preserve_trace_and_reserve_judge(self):
        gate = Barrier(4, timeout=10)
        original = reply
        dropped = False

        def change(stage, data, reject):
            nonlocal dropped
            if stage == "verify":
                scene = data["index"][0][3].split("-")[-1]
                if scene != "S4" or not dropped:
                    gate.wait()  # All initial requests must overlap.
                if scene == "S4" and not dropped:
                    dropped = True
                    return {"ok": False, "reason": "unit rejection"}
            return original(stage, data, reject)

        rows = [record(s) for s in SCENES]
        fallback = record("S4")
        fallback.update(id="second-S4", source={"dataset": "holo", "video": "second-4"})
        with patch(__name__ + ".reply", side_effect=change):
            self.assertFalse(self.execute(cap=20, workers=4, records=[*rows, fallback]))
        self.assertEqual(len(self.requests), 20)
        self.assertEqual(self.requests[-1][0], "judge")
        self.assertEqual(load(self.run_dir / "pool_stats.json")["workers"], 4)
        summary = load(self.run_dir / "demo.json")
        self.assertEqual(summary["calls"], 20)
        logs = (self.run_dir / "calls.jsonl").read_text(encoding="utf8").splitlines()
        calls = {c["id"]: c for c in map(json.loads, logs)}
        self.assertEqual(sorted(int(cid[1:5]) for cid in calls), list(range(1, 21)))
        self.assertEqual(len(logs), 20)
        rejected = load(self.run_dir / "rejections.jsonl")["id"]
        self.assertEqual(
            [r["stage"] for r in calls.values() if r["candidate"] == rejected], ["verify"]
        )
        for item in summary["items"]:
            trace = [calls[cid] for cid in item["calls"]]
            self.assertEqual([r["stage"] for r in trace], list(STAGES))
            self.assertEqual(
                [r["candidate"] for r in trace], [None, None] + [item["id"]] * 4 + [None]
            )

    def test_concurrent_workers_cannot_overdraw_small_budget(self):
        missing = self.execute(cap=10, workers=4)
        self.assertEqual(len(missing), 3)
        self.assertEqual([s for s, *_ in self.requests], list(STAGES))

    def test_same_video_across_scenes_is_only_selected_once(self):
        rows = [record("S4"), record("S3")]
        rows[1]["source"] = rows[0]["source"]
        missing = self.execute(records=rows, workers=4)
        self.assertIn("S3", missing)
        self.assertNotIn("S4", missing)
        self.assertEqual([s for s, *_ in self.requests], list(STAGES))

    def test_http_failure_counts_inflight_calls_and_stops_new_requests(self):
        gate = Barrier(2, timeout=10)
        invoke = self.invoke

        def fail(model, text, media=None):
            response = invoke(model, text, media)
            if model == ROUTES["verify"]:
                gate.wait()
                response["status"] = 429
            return response

        with patch.object(self, "invoke", fail), self.assertRaisesRegex(RuntimeError, "429"):
            self.execute(workers=2)
        self.assertEqual([s for s, *_ in self.requests], ["screen", "task", "verify", "verify"])
        self.assertEqual(load(self.run_dir / "demo.json")["calls"], 4)
        logs = (self.run_dir / "calls.jsonl").read_text(encoding="utf8").splitlines()
        self.assertEqual([json.loads(x)["status"] for x in logs], [200, 200, 429, 429])

    def test_stage_isolation_and_coverage(self):
        self.assertFalse(self.execute())
        summary = load(self.run_dir / "demo.json")
        self.assertEqual(summary["models"], ROUTES)
        self.assertEqual(summary["calls"], 19)
        for stage in STAGES:
            self.assertEqual(
                sum(s == stage for s, *_ in self.requests),
                1 if stage in ("screen", "task", "judge") else 4,
            )
        self.assertEqual(summary["screened"], 4)
        self.assertEqual({i["scene"] for i in summary["items"]}, set(SCENES))
        self.assertEqual(sum(bool(i[k]) for i in summary["items"] for k in "piu"), 12)
        logs = (self.run_dir / "calls.jsonl").read_text(encoding="utf8").splitlines()
        calls = {c["id"]: c for c in map(json.loads, logs)}
        for item in summary["items"]:
            trace = [calls[cid] for cid in item["calls"]]
            self.assertEqual([x["stage"] for x in trace], list(STAGES))
            self.assertEqual([x["model"] for x in trace], list(ROUTES.values()))
            full, pre, ask, use = (x["media_sha256"] for x in trace[2:6])
            self.assertEqual(pre, ask)
            self.assertNotIn(pre, (full, use))
            if item["scene"] == "S1":
                self.assertNotEqual(full, use)
                self.assertEqual(item["join"], 11)
            self.assertEqual(item["cut"], 12.5)
            self.assertAlmostEqual(item["use_end"], 13.54)
            self.assertEqual(item["i"]["options"][item["i"]["correct"]], "target?")
            self.assertEqual(item["status"], "review")
        self.assertFalse(list(self.work.glob("omni_pilot_*")))

    @unittest.skipUnless(FFMPEG, "FFmpeg needed for physical prefix validation")
    def test_authored_history_reuses_only_the_prefix_plus_text(self):
        def change(stage, data, reject):
            obj = original(stage, data, reject)
            if stage == "verify" and obj["scene"] == "S1":
                obj.update(origin="authored", available=None)
            return obj

        original = reply
        self.use_ffmpeg = True
        with patch(__name__ + ".reply", side_effect=change):
            self.assertFalse(self.execute())
        self.assertEqual(check.validate(self.run_dir), [])
        item = next(i for i in load(self.run_dir / "demo.json")["items"] if i["scene"] == "S1")
        self.assertEqual(item["use_end"], item["cut"])
        self.assertEqual(
            (self.run_dir / item["usage_mp4"]).read_bytes(),
            (self.run_dir / item["prefix_mp4"]).read_bytes(),
        )

    def test_any_blank_model_fails_before_first_request_or_output(self):
        for stage in STAGES:
            with self.subTest(stage=stage):
                models = {**ROUTES, stage: "  "}
                with self.assertRaisesRegex(ValueError, stage):
                    pilot.Pilot(self.run_dir, models, self.invoke, "unused", 20)
                self.assertFalse(self.requests)
                self.assertFalse(self.run_dir.exists())

    def test_rejects_multiple_valid_questions_before_generating_answers(self):
        self.reject = True
        missing = self.execute(("S3",))
        self.assertIn("S3", missing)
        self.assertEqual([s for s, *_ in self.requests], list(STAGES[:5]))
        self.assertEqual(load(self.run_dir / "demo.json")["items"], [])
        self.assertTrue((self.run_dir / "rejections.jsonl").stat().st_size)
        self.assertFalse(list((self.run_dir / "media").iterdir()))
        self.assertTrue(check.validate(self.run_dir))

    def test_hard_cap_in_library(self):
        with self.assertRaises(ValueError):
            pilot.Pilot(self.run_dir, ROUTES, self.invoke, "unused", 29)
        self.assertFalse(self.requests)

    def test_three_inquiry_rejections_and_replacements_fit_exactly_28_calls(self):
        original = reply
        inquiries = 0

        def change(stage, data, reject):
            nonlocal inquiries
            if stage == "inquiry":
                inquiries += 1
                reject = inquiries <= 3
            return original(stage, data, reject)

        rows = [record(s) for s in SCENES]
        for scene in ("S4", "S3", "S2"):
            row = record(scene)
            row.update(id=f"extra-{scene}", source={"dataset": "holo", "video": f"extra-{scene}"})
            rows.append(row)
        runner = pilot.Pilot(self.run_dir, ROUTES, self.invoke, "unused", 28)

        def cut(ff, src, a, b, dst):
            dst.write_bytes(src.read_bytes() + f"[{a},{b})".encode())

        with (
            patch(__name__ + ".reply", side_effect=change),
            patch.object(pilot, "fetch_clip", self.fetch),
            patch.object(pilot, "cutmedia", cut),
        ):
            self.assertFalse(runner.run(rows, rounds=3, batch=8, work=self.work))
        self.assertEqual(inquiries, 7)
        self.assertEqual(self.requests[-1][0], "judge")
        self.assertEqual(load(self.run_dir / "demo.json")["calls"], 28)
        with self.assertRaisesRegex(RuntimeError, "limit"):
            runner.call("screen", {}, mapping={"c0": "extra"})
        self.assertEqual(len(self.requests), 28)

    def test_one_early_rejection_leaves_exactly_twenty_calls(self):
        original = reply
        rejected = False

        def change(stage, data, reject):
            nonlocal rejected
            if stage == "verify" and not rejected:
                rejected = True
                return {"ok": False, "reason": "not a real gap"}
            return original(stage, data, reject)

        fallback = record("S4")
        fallback.update(id="second-S4", source={"dataset": "holo", "video": "second-4"})
        rows = [record(s) for s in SCENES] + [fallback]
        runner = pilot.Pilot(self.run_dir, ROUTES, self.invoke, "unused", 20)

        def cut(ff, src, a, b, dst):
            dst.write_bytes(src.read_bytes() + f"[{a},{b})".encode())

        with (
            patch(__name__ + ".reply", side_effect=change),
            patch.object(pilot, "fetch_clip", self.fetch),
            patch.object(pilot, "cutmedia", cut),
        ):
            self.assertFalse(runner.run(rows, rounds=3, batch=8, work=self.work))
        self.assertEqual(len(self.requests), 20)
        self.assertEqual(self.requests[-1][0], "judge")

    def test_no_new_calls_when_twenty_slots_are_exhausted(self):
        self.reject = True
        rows = []
        for idx in range(12):
            scene = SCENES[idx % 4]
            r = record(scene)
            r.update(id=f"row-{idx}", source={"dataset": "holo", "video": f"source-{idx}"})
            rows.append(r)
        runner = pilot.Pilot(self.run_dir, ROUTES, self.invoke, "unused", 20)

        def cut(ff, src, a, b, dst):
            dst.write_bytes(src.read_bytes() + f"[{a},{b})".encode())

        with patch.object(pilot, "fetch_clip", self.fetch), patch.object(pilot, "cutmedia", cut):
            self.assertEqual(len(runner.run(rows, rounds=10, batch=8, work=self.work)), 4)
        self.assertLessEqual(len(self.requests), 20)
        self.assertFalse(any(s == "judge" for s, *_ in self.requests))

    def test_request_limit_never_overdrawn(self):
        missing = self.execute(cap=10)
        self.assertLessEqual(len(self.requests), 10)
        self.assertGreaterEqual(len(missing), 3)
        summary = load(self.run_dir / "demo.json")
        self.assertEqual(summary["calls"], len(self.requests))
        self.assertLessEqual(len(summary["items"]), 1)
        self.assertTrue(check.validate(self.run_dir))

    def test_weak_conflict_evidence_rejected(self):
        # A single clue followed by a later check is not an unresolved conflict.
        self.omit_conflict = True
        missing = self.execute(("S4",))
        self.assertIn("S4", missing)
        self.assertEqual([s for s, *_ in self.requests], list(STAGES[:3]))
        self.assertEqual(load(self.run_dir / "demo.json")["items"], [])
        self.assertFalse(list((self.run_dir / "media").iterdir()))

    def test_cap_too_small_for_screening_all_groups(self):
        missing = self.execute(cap=2)
        self.assertLessEqual(len(self.requests), 2)
        self.assertEqual(set(missing), set(SCENES))
        self.assertEqual(load(self.run_dir / "demo.json")["calls"], len(self.requests))

    @unittest.skipUnless(FFMPEG, "Set FFMPEG or add ffmpeg to PATH for the MP4 integration test")
    def test_full_audit_and_render_with_temporary_generated_audio_and_video(self):
        self.use_ffmpeg = True
        self.assertFalse(self.execute())
        self.assertEqual(check.validate(self.run_dir), [])
        render.render(self.run_dir)
        page = (self.run_dir / "index.html").read_text(encoding="utf8")
        items = load(self.run_dir / "demo.json")["items"]
        for item in items:
            for field in ("media", "prefix_mp4", "usage_mp4"):
                self.assertIn(item[field], page)
        # Replacing an isolated prefix with its full counterpart must fail closed.
        first = items[0]
        shutil.copyfile(self.run_dir / first["media"], self.run_dir / first["prefix_mp4"])
        self.assertTrue(check.validate(self.run_dir))


if __name__ == "__main__":
    unittest.main()
