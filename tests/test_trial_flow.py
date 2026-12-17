"""Fixture-only pilot tests. No URLs, recordings, credentials or provider requests."""
import contextlib
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from omni import trial
from omni.trial_api import Ledger, TrialFailure
from omni.trial_config import ROLES, Trial, parse
from omni.trial_language import trace_inputs
from omni.trial_audit import ledger as read_ledger
from tests import test_trial_dialog


def config():
    return Trial({k: "synthetic-" + k for k in ROLES}, {k: "text" for k in ROLES}, ("S1",), 12, 3)


class TrialTests(unittest.TestCase):
    def test_blank_invalid_and_roundtrip(self):
        text = config().serialize()
        for bad in ("", "sk-private", "scribe_v3", "a word", "x\nkey=extra"):
            with self.assertRaises(ValueError):
                parse(text.replace("synthetic-audio", bad))
        self.assertEqual(parse("# example\n" + text), config())
        self.assertEqual(parse(text.replace("max_calls = 12", "max_calls = 48")).max_calls, 48)

    def test_ceiling_and_prior_attempts(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            run = Path(td) / "trial-synthetic"
            run.mkdir()
            ledger = Ledger(run, config(), 3, lambda *a: {"json": {"ok":True}, "status":200})
            def submit(_):
                try:
                    ledger.request("S1", "miner", "mine", "test", {})
                    return True
                except TrialFailure:
                    return False
            with ThreadPoolExecutor(8) as pool:
                self.assertEqual(sum(pool.map(submit, range(20))), 3)
            self.assertEqual(trial.prior_attempts(Path(td)), 3)

    def test_full_synthetic_trajectory(self):
        self._trajectory("zh")

    def test_english_synthetic_trajectory(self):
        self._trajectory("en")

    def _trajectory(self, language):
        fx = test_trial_dialog.TrialDialog()
        fx.setUp()
        fx.responses["feedback"]["support"] = ["EV_001"]
        e = [dict(id="e1", modality="video", start=0, end=1, evidence_ready=1, fact="private-marker"),
             dict(id="e2", modality="audio", start=1, end=2, evidence_ready=2, fact="merged"),
             dict(id="e3", modality="video", start=3, end=5, evidence_ready=5, fact="on-screen")]
        responses = dict(fx.responses,
            mine={"picks":[dict(window="w0",events=["e0"])]},
            extract=dict(evidence=e),
            support_check=dict(one_fact=True,unambiguous=True,value="proof-only",
                               citations=[dict(id="EV_001",quote="private-marker")],unresolved_risks=[]),
            gap=dict(goal="goal", slot="number", method="report",
                     states=[dict(value=0,output="do-X"),dict(value=1,output="do-Y")],
                     anchors=dict(join_after="EV_002", context=["EV_003"],truth=["EV_001"]),
                     ready_at_end=["EV_001","EV_003"]),
            visual=dict(facts=[], ongoing_actions=[], unknown_facts=[]),
            audio=dict(facts=[], ongoing_actions=[], unknown_facts=[]))
        r = dict(id="test", source=dict(video="v",dataset="holo"), start=10, end=20,
                 events=[[10,11,"action","index-marker"]])
        def provider(spec, cfg, dest, ff, role, prompt, media):
            step = next(k for k in responses if "rule-"+k+"-end" in prompt)
            self.assertNotIn("proof-only",prompt)
            if language == "en":
                self.assertNotRegex(prompt, r"[\u4e00-\u9fff]")
            else:
                self.assertIn("输入数据\n", prompt)
            ip = trace_inputs(prompt)
            if step=="support_check":
                self.assertEqual(set(ip),{"slot","method","evidence"})
                self.assertEqual([e["id"] for e in ip["evidence"]],["EV_001"])
            if step == "gap":
                self.assertEqual(set(ip), {"scene", "definition", "evidence", "duration"})
                self.assertNotIn("index-marker", prompt)
                self.assertEqual([e["id"] for e in ip["evidence"]], ["EV_001","EV_002","EV_003"])
            if step in ("audio", "visual"):
                self.assertEqual(ip, {"goal":"goal"})
                self.assertEqual(media.name, "S1-prefix.mp4")
            if step == "choice_check":
                opts = ip["options"]
                responses[step]["valid_questions"] = [opts.index("Q")]
            return dict(status=200,json=responses[step],usage={"prompt_tokens_details":{"audio_tokens":2}})
        real = Ledger.request
        def fixture(self, scene, role, step, prompt, inputs, media=None):
            return real(self, scene, role, step, "rule-"+step+"-end\n"+prompt, inputs, media)
        def clip(*args):
            args[-1].write_bytes(b"\0\0\0\x18ftyp"+b"synthetic-"+str(len(args)).encode())
        def fetch(source, start, end, path, **opts):
            path.parent.mkdir(exist_ok=True)
            clip(path)
            return dict(near_silent=False, sha256=trial.pilot.digest(path), duration_s=10, audio_duration_s=10)
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(Ledger, "request", fixture), patch("omni.trial.invoke", provider), \
                patch("omni.trial_flow.stream.fetch_clip", side_effect=fetch), \
                patch("omni.trial_flow.compress", side_effect=lambda ff, src, dst, dur: clip(dst)), \
                patch("omni.trial_flow.pilot.cutmedia", side_effect=clip):
            root = Path(td)
            conf=config()
            conf.language=language
            conf.max_calls=13
            trial.launch(root, "trial-demo", conf, {}, "ff", {}, {"S1":{"w0":r}}, 127)
            data = json.loads((root/"trial-demo"/"annotations.json").read_bytes())
            self.assertEqual(data["items"][0]["status"], "pending", data["items"][0])
            self.assertEqual(data["summary"]["overall"], 140)
            self.assertEqual(data["summary"]["language"], language)
            self.assertEqual(len(read_ledger(root / "trial-demo")), 13)
            self.assertEqual(data["items"][0]["timeline"]["cut"], 15.001)
            self.assertTrue((root/"trial-demo"/"preview.html").is_file())
