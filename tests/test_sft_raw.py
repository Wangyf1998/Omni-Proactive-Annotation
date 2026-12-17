"""Raw-path tests. All requests are intercepted before transport."""

import contextlib
import importlib.util
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HAS_DEPS = all(importlib.util.find_spec(n) for n in ("langgraph", "ijson", "langdetect"))
if HAS_DEPS:
    from omni.sft.__main__ import default_demo, from_demo, main
    from omni.sft.raw.mining import balanced, proposals
    from omni.sft.raw.pipeline import select
    from omni.sft.raw.sources import Corpus, Event, Recording, hd_pickle

CONFIG = Path(__file__).resolve().parents[1] / "sft.example.ini"


def sessions():
    return [
        Event(1, 1, 3, "insert cartridge"),
        Event(2, 4, 6, "close compartment"),
        Event(3, 12, 13, "rotate device"),
        Event(4, 14, 15, "What do you see on the screen?", "speech", "instructor"),
        Event(5, 16, 18, "The main menu", "speech", "operator"),
        Event(6, 22, 23, "press button"),
        Event(7, 26, 27, "The light is red.", "speech", "instructor"),
        Event(8, 28, 29, "No, the light is green.", "speech", "operator"),
        Event(9, 32, 33, "inspect light"),
        Event(10, 34, 35, "It is green.", "speech", "operator"),
    ]


@unittest.skipUnless(HAS_DEPS, "requires SFT extras")
class RawTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "output"
        self.data = self.root / "data"
        self.data.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith("SFT_")}
        ctx = patch.dict(os.environ, env, clear=True)
        ctx.start()
        self.addCleanup(ctx.stop)

    def cli(self, *args, exit_code=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            actual = main(
                [
                    "raw",
                    "--config",
                    str(CONFIG),
                    "--dataset-root",
                    str(self.data),
                    "--out",
                    str(self.out),
                    *args,
                ]
            )
        self.assertEqual(actual, exit_code, stderr.getvalue())
        return json.loads(stdout.getvalue().splitlines()[-1])

    def test_discovery_native_layout_and_bad_times(self):
        path = self.data / "R101" / "Export_py"
        path.mkdir(parents=True)
        (path / "Video_pitchshift.mp4").touch()
        (path / "Video_compress.mp4").touch()
        (self.data / "holo-all-ranges.json").write_text(
            json.dumps(
                [
                    dict(
                        video_name="R101",
                        events=[
                            dict(
                                id=2,
                                start=1,
                                end=2,
                                label="Fine grained action",
                                attributes={"Verb": "add", "Noun": "milk"},
                            )
                        ],
                    )
                ]
            )
        )
        (self.data / "HD_EPIC_Narrations.csv").write_text(
            "unique_narration_id,video_id,narration,start_timestamp,end_timestamp\ne1,P01,Add milk,2,3\ne2,P01,Stir,6,7\ne3,P01,Pour water,10,15\n"
        )
        (self.data / "HD_EPIC_Sounds.csv").write_text(
            "video_id,start_sample,stop_sample,class\nP01,48000,96000,bell\n"
        )
        (self.data / "P01.mp4").touch()
        (self.data / "complete_step_annotations.json").write_text(
            json.dumps(
                {
                    "1_7": {
                        "recording_id": "1_7",
                        "steps": [
                            dict(step_id=2, start_time=-1, end_time=-1, description="missing"),
                            dict(
                                step_id=3,
                                start_time=7,
                                end_time=12,
                                description="Measure-Measure water",
                            ),
                        ],
                    }
                }
            )
        )
        for view in ("hololens/sync/pv", "gopro/resolution_360p"):
            folder = self.data / view
            folder.mkdir(parents=True)
            (folder / "1_7_360p.mp4").touch()
        corpus = Corpus([self.data], self.out)
        recs = {r.video: r for r in corpus.recordings()}
        self.assertEqual(set(recs), {"R101", "P01", "1_7"})
        self.assertEqual(recs["P01"].events[0].start, 1)
        self.assertEqual(len(recs["1_7"].events), 1)
        self.assertIn("gopro", corpus.sources("1_7")[0].file.parts)
        self.assertEqual(corpus.sources("R101")[0].file.name, "Video_pitchshift.mp4")
        with patch("requests.Session.post") as network:
            summary = self.cli("--index-only")
            network.assert_not_called()
        self.assertEqual(len(summary["datasets"]), 3)
        self.assertEqual(summary["requests"], 0)
        self.assertEqual(sum(summary["by_rule"].values()), summary["rule_proposals"])
        fake = self.data / "HD_EPIC_Narrations.pkl"
        fake.write_bytes(b"unsupported")
        with self.assertRaises(ValueError):
            list(hd_pickle(fake))

    def test_time_order_all_four_scenes(self):
        items = list(balanced(proposals(Recording("holoassist", "R0", sessions(), 40), None)))
        self.assertEqual([p.case.scene for p in items[:4]], ["S1", "S2", "S3", "S4"])
        cases = {p.case.scene: p.case for p in items[:4]}
        self.assertEqual(items[1].rule, "request_then_readback")
        self.assertEqual(cases["S4"].mode, "recheck")
        self.assertLess(cases["S2"].files["prefix"].range_s[1], 14)
        self.assertGreater(cases["S2"].files["supplement"].range_s[0], 15)
        self.assertLess(
            cases["S1"].files["supplement"].range_s[1], cases["S1"].files["prefix"].range_s[0]
        )
        self.assertGreater(cases["S4"].files["prefix"].range_s[1], 29)
        self.assertGreater(cases["S4"].files["supplement"].range_s[0], 29)
        self.assertLess(cases["S3"].files["prefix"].range_s[1], 22)
        with self.assertRaises(ValueError):
            select(
                items,
                SimpleNamespace(
                    routes={"miner": SimpleNamespace(identity=lambda: {})},
                    generate=lambda *args: {"selected": ["not-in-batch"]},
                ),
                "prompt",
                self.out,
                "en",
            )

    def test_reversal_and_intervening_repair(self):
        rows = sessions()
        rows.insert(1, Event(11, 3.1, 3.5, "withdraw cartridge"))
        rows.insert(-2, Event(12, 30, 30.5, "replace light"))
        choices = proposals(Recording("holoassist", "r", rows, 40), None)
        self.assertFalse(any(p.anchors[0] == 1 for p in choices))
        self.assertFalse(any(p.case.scene == "S4" for p in choices))

    def install_clips(self, scenes=("S2", "S4")):
        root = default_demo()
        if (
            not shutil.which(os.environ.get("FFMPEG", "ffmpeg"))
            or not (root / "records/S2.json").is_file()
        ):
            self.skipTest("needs FFmpeg and included starter excerpts")
        raw = []
        for scene in scenes:
            r = json.loads((root / "records" / f"{scene}.json").read_text("utf8"))
            raw.append({"video_name": r["video_id"], "events": r["source_events"]})
            for c in r["teacher_1_input"]["clips"]:
                name = f"{r['video_id']}--{c['source_start_s']}--{c['source_end_s']}.mp4"
                shutil.copyfile(root / c["file"], self.data / name)
        (self.data / "holo-all-ranges.json").write_text(json.dumps(raw), encoding="utf-8")
        return {case.video_id: data for case, data in from_demo(root, "replay")}

    def test_real_clips_from_raw_events_to_sft(self):
        fixtures = self.install_clips(("S1", "S2", "S3", "S4"))
        calls = []
        video = {
            scene: next(k for k in fixtures if k.startswith(prefix))
            for scene, prefix in zip(("S1", "S2", "S3", "S4"), ("R089", "R076", "R061", "R209"))
        }
        # Mock responses only. Automatic cuts end before the milk and the second button
        # test, so the longer manual examples cannot be used as answers to those requests.
        coffee, remote = fixtures[video["S1"]], fixtures[video["S3"]]
        for item, hidden, visible_time, obs, source in (
            (coffee, "H2", [110.1], "The cup is on the work surface.", []),
            (remote, "O2", [188.512, 189.779], "The operator picks up the remote.", [76]),
        ):
            fact = next(f for f in item["evidence"]["facts"] if f["id"] == hidden)
            if hidden == "O2":
                fact["time_s"] = [196.1, 198.121]
            item["evidence"]["facts"] = [
                dict(
                    id="V1",
                    time_s=visible_time,
                    modality="visual",
                    observation=obs,
                    source_ids=source,
                ),
                fact,
            ]
            interaction = item["interaction"]
            interaction.update(
                visible_ids=["V1"],
                query_anchor_ids=["V1"],
                held_out_ids=[hidden],
                offline_ids=[],
                support_ids=["V1", hidden],
            )
            interaction["feedback"]["support_ids"] = [hidden]
        coffee["interaction"].update(
            goal="I need one packet of sweetener in this coffee. Do I still need to add it?",
            direct_answer="You already added the packet.",
            final_answer="No more sweetener is needed.",
            possibilities=["The packet is in the cup.", "The packet has not been added."],
        )
        coffee["interaction"]["feedback"]["payload"] = "I already emptied the packet into the cup."
        remote["interaction"].update(
            goal="Record whether the down button gets a response.",
            slot="The response to the down button",
            ask="Can you press the down button and let me hear it?",
            direct_answer="There was a brief response.",
            final_answer="Log a brief response.",
            possibilities=["The device responds.", "The device remains silent."],
        )

        def fake(url, **kwargs):
            content = kwargs["json"]["messages"][1]["content"]
            if isinstance(content, list):
                req = json.loads(content[0]["text"])
                videos = [e for e in content if e["type"] == "video_url"]
                self.assertEqual(len(videos), len(req["clips"]))
                self.assertNotIn("goal", req)
                data = fixtures[req["video_id"]]["evidence"]
                data = {
                    "facts": [f for f in data["facts"] if f["id"] != "O2" or len(videos) == 1],
                    "limits": [],
                }
                calls.append("evidence")
            else:
                req = json.loads(content)
                if "candidates" in req:
                    data = {"selected": [v["id"] for v in req["candidates"]]}
                    calls.append("miner")
                else:
                    data = fixtures[video[req["scene"]]]["interaction"]
                    if req["scene"] == "S4":
                        data["offline_ids"] = ["O1"]
                    calls.append("interaction")
            doc = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}]}
            return SimpleNamespace(content=json.dumps(doc).encode(), status_code=200)

        opts = ["--limit", "4", "--workers", "2", "--max-calls", "9"]
        with patch("requests.Session.post", side_effect=fake):
            result = self.cli(*opts)
            self.assertEqual(result["status"], {"ok": 3, "review": 1})
            self.assertEqual(result["by_scene"]["S4"], {"review": 1})
            self.assertEqual(result["requests"], {"miner": 1, "interaction": 4, "evidence": 4})
            self.assertEqual(result["instances"], 12)
            self.assertEqual(result["review_instances"], 4)
            self.assertEqual(self.cli(*opts)["cache_hits"], 9)
            self.assertEqual(len(calls), 9)
        for r in map(json.loads, (self.out / "audit.jsonl").read_text("utf8").splitlines()):
            c = r["candidate"]
            for name, clip in c["files"].items():
                self.assertTrue((self.out / clip["file"]).is_file())
                self.assertIn(name, r["hashes"])
            if c["scene"] == "S4":
                self.assertLess(c["files"]["supplement"]["range_s"][1], 40)
                self.assertGreater(c["files"]["prefix"]["range_s"][0], 180)
            elif c["scene"] == "S2":
                self.assertLess(c["files"]["prefix"]["range_s"][1], 249.921)
                self.assertGreater(c["files"]["supplement"]["range_s"][0], 252.297)
            elif c["scene"] == "S1":
                self.assertEqual(
                    c["files"]["full"]["range_s"][1], c["files"]["prefix"]["range_s"][1]
                )
                self.assertLess(
                    c["files"]["supplement"]["range_s"][1], c["files"]["prefix"]["range_s"][0]
                )
            elif c["scene"] == "S3":
                self.assertLess(c["files"]["prefix"]["range_s"][1], 192.726)
                self.assertLess(c["files"]["supplement"]["range_s"][1], 200.2)
        self.assertTrue((self.out / "timeline.html").exists())

    def test_prepare_is_offline_and_later_budget_is_shared(self):
        self.install_clips()
        with patch("requests.Session.post") as http:
            summary = self.cli("--prepare-only", "--scenes", "S2")
            self.assertEqual(summary["status"], {"prepared": 1})
            http.assert_not_called()
            self.assertTrue((self.out / "candidates.jsonl").read_text("utf8").strip())
            http.return_value = SimpleNamespace(status_code=503, content=b"")
            summary = self.cli("--scenes", "S2", "S4", "--max-calls", "1", exit_code=1)
            self.assertEqual(http.call_count, 1)
            self.assertEqual(summary["status"]["error"], 2)
            self.assertEqual((self.out / "instances.jsonl").read_text("utf-8"), "")
