import copy
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from tests import test_trial_dialog
from omni.trial_refine import refine_dialog, recoverable
from omni.trial_flow import from_evidence
from omni.trial_api import endpoints
from omni.trial_evidence import check_support
from omni.trial_support import probe
from omni.trial_config import Trial, ROLES, parse

class RefineCase(unittest.TestCase):
    def setUp(self):
        self.fx=test_trial_dialog.TrialDialog()
        self.fx.setUp()
        old=self.fx.trial()
        self.before=dict(old,goal="goal", visible_history=dict(audio={},visual={}),
                  gap=dict(slot="slot",method="get"),event_group_id="test", start=10,
                  evidence=[dict(id="e1",modality="speech",fact="private",start=10,end=12,evidence_ready=11)],
                  anchors=dict(truth=["e1"]))
        self.before["checks"]["flags"]=["source_disagreement","constructor_risks","feedback_minimal"]
        self.before["i"]={"old":"never carried"}
        self.before["checks"]["choice_check"]={"reasons":["old vote"]}
        self.fx.responses["choice_check"].pop("valid_questions")
        self.sent=[]
    def call(self,role,step,prompt,inputs):
        self.sent.append(step)
        self.assertNotEqual(step,"perception")
        self.assertNotIn("old vote",str(inputs))
        self.assertNotIn("never carried",str(inputs))
        if step=="feedback":
            self.assertEqual(inputs["evidence"][0]["evidence_ready"],1)
        obj=self.fx.responses[step]
        if step=="choice_check":
            obj["valid_questions"]=[inputs["options"].index("Q")]
        return obj
    def test_preserve_upstream(self):
        old=copy.deepcopy(self.before)
        result=refine_dialog(self.before,self.call)
        self.assertEqual(old,self.before)
        self.assertEqual(result["p"],old["p"])
        self.assertIn("u",result)
        self.assertEqual(len(self.sent),6)
        self.assertEqual(result["checks"]["flags"],["source_disagreement","constructor_risks"])
        self.assertEqual(result["status"],"review")
    def test_no_reroll(self):
        self.before["checks"]["perception"]["unresolved_risks"]=["unresolved"]
        self.before["p"]["answer"]="REVIEW"
        r=refine_dialog(self.before,self.call)
        self.assertEqual(r["p"],self.before["p"])
        self.assertNotIn("i",r)
        self.assertNotIn("u",r)
        self.assertFalse(self.sent)
    def test_bad_truth_fails_before_request(self):
        self.before["anchors"]["truth"]=["undocumented"]
        with self.assertRaises(ValueError):
            refine_dialog(self.before,self.call)
        self.assertFalse(self.sent)

    def test_slot_check_never_uses_earlier_questions_or_predictions(self):
        self.before.update(scene="S1",end=15,goal="prior-goal",evidence=[
            dict(id="e1",start=10,end=11,modality="video",fact="one"),
            dict(id="e2",start=12,end=13,modality="audio",fact="music")])
        def respond(role,step,prompt,inputs):
            self.sent.append(step)
            self.assertNotIn("prior-goal",str(inputs))
            self.assertNotIn("output1",str(inputs))
            if step=="gap":
                return dict(insufficient=True)
            self.assertEqual(set(inputs),{"slot","method","evidence"})
            self.assertEqual([e["start"] for e in inputs["evidence"]],[0])
            return dict(insufficient=True)
        self.assertEqual(probe(self.before,respond), "support_unverified")
        self.assertEqual(probe(self.before,respond,True), "no_task")
        self.assertEqual(self.sent,["support_check","gap"])
        self.assertEqual(self.before["evidence"][0]["start"],10)


class RecoveryTests(unittest.TestCase):
    def test_unsupported_and_invented_quotes_block_progress(self):
        ev=[dict(id="EV_001",fact="one mark",start=0,end=1,modality="video")]
        good=dict(one_fact=True,unambiguous=True,unresolved_risks=[],value="one",
                  citations=[dict(id="EV_001",quote="one mark")])
        for change in (dict(insufficient=True),dict(unresolved_risks=["missing"]),dict(one_fact=1),
                       dict(citations=[]),dict(citations=[dict(id="EV_001",quote="two marks")]),
                       dict(citations=[dict(id="EV_002",quote="one mark")])):
            with self.assertRaises(ValueError):
                check_support(lambda *_:dict(good,**change),dict(slot="s",method="m"),
                              ev,dict(truth=["EV_001"]))

    def test_gateway_gemini_stays_on_media_origin(self):
        spec=Trial(dict.fromkeys(ROLES, "demo"),dict.fromkeys(ROLES,"text"),("S1",),12,1)
        spec.models["audio"]="gemini-demo"
        spec.routes["audio"]="gateway_gemini"
        with patch("omni.settings.provider_options",return_value=[{},{}]), \
             patch("omni.settings.api_credentials",return_value=("https://test.invalid/v1/","dummy")), \
             patch("omni.client.Client"):
            output=endpoints(parse(spec.serialize()),{"api":{}})
            self.assertEqual(output["audio"],("https://test.invalid/v1beta","dummy","gemini_inline"))
            self.assertEqual(output["critic"][0],"https://test.invalid/v1/")
        spec.models["audio"]="other"
        with self.assertRaises(ValueError):
            parse(spec.serialize())

    def test_boundary_diagnostic_ends_after_crop(self):
        events=[dict(id="x",start=0,end=1,clipped=True)]
        raw=dict(evidence=[dict(modality="video",match="exact",source_event="x",fact="clipped-marker")]+
                 [dict(modality="video",match="extra",fact="fact",start=t,end=t+1) for t in (1,3,5)])
        orig=dict(stage="extract",status="rejected",scene="S1",start=9,end=19,event_group_id="g",
                  operations=[],media="media/S1-full.mp4")
        q=dict(step="extract_format",scene="S1",event_group_id="g",media_sha256="test",model="m")
        doc=dict(items=[dict(attempts=[orig])],models={"extractor":"m"})
        with patch("omni.trial_refine.read_ledger",return_value=[
                (q,dict(parsed=raw,status=200),dict(duration=10,events=events))]):
            self.assertEqual(len(list(recoverable(None,doc))),1)
        class Stub:
            def request(self,scene,role,step,prompt,inputs):
                if step=="support_check":
                    return dict(one_fact=True,unambiguous=True,unresolved_risks=[],value="minimum",
                                citations=[dict(id="EV_002",quote="fact")])
                assert step=="gap" and "clipped-marker" not in str(inputs)
                return dict(goal="goal",slot="slot",method="method",
                        states=[dict(value=k,output=str(k)) for k in [1,2]],
                        anchors=dict(join_after="EV_003",context=["EV_004"],truth=["EV_002"]),
                        ready_at_end=["EV_002","EV_004"])
        with TemporaryDirectory() as temp, patch("omni.pilot.cutmedia") as crop:
            row=from_evidence(orig,raw,events,10,Path(temp),"ff",Stub(),through_cut_only=True)
            self.assertEqual((row["stage"],row["status"]),("trim","review"))
            self.assertTrue(row["diagnostic_only"])
            self.assertEqual(row["operations"][0]["observation_id"],"EV_001")
            self.assertNotIn("p",row)
            crop.assert_called_once()
