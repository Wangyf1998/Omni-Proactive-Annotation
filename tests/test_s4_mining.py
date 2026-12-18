"""Offline tests for Benchmark S4 event retrieval. No audiovisual truth is inferred here."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from omni.s4.mining import discover


class S4MiningTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "annotations"

    def write(self, file, text):
        target = self.root / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return target

    def captain(self, steps, name="1_2"):
        data = {
            "recording_id": name,
            "steps": [
                dict(start_time=a, end_time=b, description=text, has_errors=error)
                for a, b, text, error in steps
            ],
        }
        self.write("complete_step_annotations.json", json.dumps([data]))
        return self.write(f"{name}_360p.mp4", "")

    def hd(self, text):
        self.write(
            "HD_EPIC_Narrations.csv",
            "unique_narration_id,video_id,narration,start_timestamp,end_timestamp\n" + text,
        )

    def test_count_without_dialogue_and_unchanged_source_clock(self):
        media = self.captain(
            [(1, 2, "Place packets in the box", False), (4, 7, "Count packets in the box", False)]
        )
        [row] = discover([self.root], self.out)
        self.assertEqual(row["rule"], "recount")
        self.assertRegex(row["id"], r"^s4_[a-f0-9]{20}$")
        self.assertEqual(Path(row["file"]), media.resolve())
        self.assertEqual(row["video_id"], "1_2")
        self.assertEqual(row["offset_s"], 0)
        self.assertEqual(row["end_s"], 7)
        self.assertGreaterEqual(row["cut_s"], 2)
        self.assertLess(row["cut_s"], 4)
        self.assertEqual(row["events"][1]["start_s"], 4)
        self.assertEqual(
            set(row),
            {
                "id",
                "dataset",
                "video_id",
                "file",
                "offset_s",
                "start_s",
                "cut_s",
                "end_s",
                "events",
                "rule",
            },
        )

    def test_synchronized_device_sound_with_excerpt_and_missing_media(self):
        self.hd(
            "a,HD1,Grab timer,100,101\nb,HD1,Press timer button,104,105\n"
            "c,HD1,Inspect timer,108,113\nd,HD2,Grab timer,100,102\n"
        )
        self.write(
            "HD_EPIC_Sounds.csv",
            "video_id,start_sample,stop_sample,class\n"
            f"HD1,{105 * 48000},{107 * 48000},Timer_beeping\n",
        )
        self.write("HD1--99--112.mp4", "")
        self.write("HD1--98--112.mp4", "")
        self.write("annotations/HD2.mp4", "")
        self.write("annotations/mirror/HD_EPIC_Narrations.csv", "bogus")
        rows = discover([self.root], self.out)
        stats = json.loads((self.out / "mining_summary.json").read_text("utf-8"))
        self.assertEqual(stats["missing_media"], 1)
        self.assertEqual(stats["requests"], 0)
        self.assertEqual(stats["candidates"], 1)
        [row] = rows
        self.assertEqual(row["rule"], "device_response")
        self.assertIn(row["offset_s"], (98, 99))
        self.assertGreaterEqual(row["start_s"], row["offset_s"])
        self.assertLessEqual(row["end_s"], 112)
        self.assertLess(row["cut_s"], 104)
        self.assertEqual([r["id"] for r in row["events"]], ["a", "b", "sound:2"])
        self.assertEqual(row["events"][2]["start_s"], 105)

    def test_repairs_single_error_and_missing_context_do_not_create_candidates(self):
        self.captain(
            [
                (1, 2, "Move cover", False),
                (5, 7, "Replace cover", False),
                (8, 10, "Inspect cover", False),
                (11, 13, "Press button", True),
                (30, 31, "Measure water", False),
            ]
        )
        self.assertEqual(list(discover([self.root], self.out)), [])

    def test_same_object_priority_and_round_robin(self):
        self.captain(
            [
                (1, 3, "Mix dough", False),
                (7, 10, "Measure oil", False),
                (21, 22, "Put tray in oven", False),
                (24, 26, "Inspect tray", False),
            ]
        )
        self.hd("a,X,Place bowl,2,3\nb,X,Weigh bowl,5,7\n")
        self.write("X.mp4", "")
        rows = list(discover([self.root], self.out))
        self.assertEqual([r["rule"] for r in rows], ["measurement", "inspection", "measurement"])
        [best] = discover([self.root], self.out, dataset="captaincook4d", per_video=1)
        self.assertEqual(best, rows[1])
        self.assertEqual(best["dataset"], "captaincook4d")
        with self.assertRaises(ValueError):
            discover([self.root], self.out, per_video=0)

    @unittest.skipUnless(importlib.util.find_spec("ijson"), "HoloAssist uses ijson")
    def test_holoassist_requests_are_held_out_and_the_report_is_included(self):
        def speech(i, start, end, speaker, text):
            attrs = {"Transcription": text, "Conversation Purpose": speaker}
            return dict(label="Conversation", id=i, start=start, end=end, attributes=attrs)

        events = [
            dict(
                label="Fine grained action",
                id=1,
                start=2,
                end=4,
                attributes={"Verb": "hold", "Noun": "scale"},
            ),
            speech(2, 6, 7, "Instructor", "What does the scale say?"),
            speech(3, 8, 9, "Student", "It reads 200 grams."),
        ]
        rec = {"video_name": "R0", "events": events, "videoMetadata": {"duration": {"seconds": 10}}}
        self.write("sessions.json", json.dumps([rec]))
        self.write("R0/Export_py/Video_pitchshift.mp4", "")
        [row] = discover([self.root], self.out)
        self.assertEqual(row["rule"], "request_readback")
        self.assertLess(row["cut_s"], 6)
        self.assertLessEqual(row["end_s"], 10)
        self.assertEqual(row["events"][-1]["words"], "It reads 200 grams.")
        self.assertEqual(row["events"][-1]["speaker"], "operator")

    def test_no_window_from_a_sound_alone_or_an_invalid_excerpt(self):
        self.hd("a,X,Place apple,2,3\nb,X,Weigh apple,6,7\nc,X,Show label,27,29\n")
        self.write(
            "HD_EPIC_Sounds.csv",
            f"video_id,start_sample,stop_sample,class\nX,{4 * 48000},{5 * 48000},Click\n",
        )
        self.write("X--0--6.mp4", "")
        self.write("X--25--30.mp4", "")
        self.assertEqual(list(discover([self.root], self.out)), [])

    @unittest.skipUnless(importlib.util.find_spec("ijson"), "HoloAssist uses ijson")
    def test_move_cut_before_whole_spoken_request_even_when_press_overlaps(self):
        events = [
            dict(
                label="Fine grained action",
                id=1,
                start=2,
                end=4,
                attributes={"Verb": "grab", "Noun": "remote"},
            ),
            dict(
                label="Conversation",
                id=2,
                start=5,
                end=7,
                attributes={
                    "Transcription": "Test the remote by pressing this button.",
                    "Conversation Purpose": "Instructor",
                },
            ),
            dict(
                label="Conversation",
                id=3,
                start=7.1,
                end=8.3,
                attributes={"Transcription": "The blue one.", "Conversation Purpose": "Instructor"},
            ),
            dict(
                label="Fine grained action",
                id=4,
                start=7.5,
                end=10,
                attributes={"Verb": "press", "Noun": "button"},
            ),
        ]
        self.write("sessions.json", json.dumps([dict(video_name="R1", events=events)]))
        self.write("R1/Export_py/Video_pitchshift.mp4", "")
        [row] = discover([self.root], self.out)
        self.assertGreaterEqual(row["cut_s"], 4)
        self.assertLess(row["cut_s"], 5)
        self.assertEqual(row["rule"], "actuation")

    def test_nonverbal_device_cue_can_anchor_a_later_visual_check(self):
        self.hd("a,X,Inspect timer,6,7\n")
        self.write(
            "HD_EPIC_Sounds.csv",
            f"video_id,start_sample,stop_sample,class\nX,{2 * 48000},{4 * 48000},Timer_beeping\n",
        )
        self.write("X.mp4", "")
        [row] = discover([self.root], self.out)
        self.assertEqual(row["events"][0]["verb"], "sound")
        self.assertGreaterEqual(row["cut_s"], 4)
        self.assertLess(row["cut_s"], 6)

    @unittest.skipUnless(importlib.util.find_spec("ijson"), "HoloAssist uses ijson")
    def test_reserve_interaction_time_without_splitting_an_utterance(self):
        events = [
            dict(
                label="Fine grained action",
                id=1,
                start=2,
                end=4,
                attributes={"Verb": "grab", "Noun": "tray"},
            ),
            dict(
                label="Conversation",
                id=2,
                start=5,
                end=8,
                attributes={
                    "Transcription": "We should continue.",
                    "Conversation Purpose": "Student",
                },
            ),
            dict(
                label="Fine grained action",
                id=3,
                start=10,
                end=13,
                attributes={"Verb": "inspect", "Noun": "tray"},
            ),
        ]
        self.write("sessions.json", json.dumps([dict(video_name="R2", events=events)]))
        self.write("R2/Export_py/Video_pitchshift.mp4", "")
        [row] = discover([self.root], self.out)
        self.assertGreaterEqual(row["cut_s"], 4)
        self.assertLessEqual(row["cut_s"], 5)
