"""Recovery is a bounded, recorded operation, never new factual evidence."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from omni.trial_api import Ledger, TrialFailure
from omni.trial_config import Trial, ROLES
from omni.trial_flow import run_scene
from omni.trial_replay import check_window


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.transport = Mock()
        self.spec = Trial({role:"mock" for role in ROLES}, {}, ("S1",), 48, 4)
        self.ledger = Ledger(self.dir, self.spec, 48, self.transport)
        self.group = {f"w{n}":dict(id=f"example{n}",start=10,end=40,
                     source={"video":str(n),"dataset":"fake"}, events=[[11,13,"action","test"]])
                     for n in range(3)}
        self.picks = [{"window":k,"events":["e0"]} for k in self.group]
        self.transport.return_value = dict(json={"picks":self.picks}, status=200)

    @patch("omni.trial_flow._candidate")
    def test_replacements_do_not_hide_rejections_or_continue_after_success(self, attempt):
        attempt.side_effect = [
            dict(scene="S1",stage="timeline",status="rejected",message="short"),
            dict(scene="S1",stage="complete",status="pending")]
        with redirect_stdout(StringIO()):
            out = run_scene("S1", self.group, self.dir,"ff",self.ledger)
        self.assertEqual(out["attempt_number"], 2)
        self.assertEqual(out["attempts"][0]["message"], "short")
        self.assertEqual(len(list(self.dir.glob("*-candidate.json"))), 2)
        self.assertEqual(out["mining"][0]["eligible"], 3)
        self.assertEqual([c.args[1] for c in attempt.call_args_list],["w0","w1"])

    @patch("omni.trial_flow._candidate")
    def test_do_not_retry_system_errors(self, attempt):
        attempt.return_value = dict(scene="S1",stage="audio",status="error",message="HTTP")
        with redirect_stdout(StringIO()):
            out = run_scene("S1", self.group, self.dir,"ff",self.ledger)
        self.assertEqual(out["status"],"error")
        attempt.assert_called_once()

    def test_format_retry_charged_to_same_budget(self):
        bad = dict(json=None,status=200,raw=b'{"choices":[{"finish_reason":"stop","message":{"content":"{"}}]}')
        self.transport.side_effect = [bad,dict(status=200,json={"picks":[]}),bad]
        self.ledger.cap = 3
        with redirect_stdout(StringIO()):
            self.assertEqual(self.ledger.request("S1","miner","mine","rule",{}),{"picks":[]})
            with self.assertRaises(TrialFailure):
                self.ledger.request("S1","miner","mine","rule",{})
        self.assertEqual(self.ledger.format_retries,{"S1":["mine"]})
        self.assertEqual(len(list((self.dir/"requests").glob("*-request.json"))),3)
        self.assertEqual(self.transport.call_count,3)

    def test_refusal_not_retried(self):
        self.transport.return_value = dict(json=None,status=200,
            raw=b'{"choices":[{"finish_reason":"stop","message":{"refusal":"reason","content":"text"}}]}')
        with redirect_stdout(StringIO()), self.assertRaises(TrialFailure):
            self.ledger.request("S1","miner","mine","rule",{})
        self.transport.assert_called_once()

    def test_one_to_many_never_replayed_as_one_to_one(self):
        src = dict(duration=10,events=[dict(id="e0",start=0,end=2)])
        obs = dict(id="v1",source_event="e0",start=0,end=2,modality="audio",fact="synthetic")
        r = check_window(src,dict(evidence=[obs,dict(obs,id="v2")]),
                         dict(anchors=dict(truth=["e0"],context=["v1"])))
        self.assertEqual(r["route"],"anchor_repair")
        self.assertEqual(r["ambiguous_or_missing"],1)
