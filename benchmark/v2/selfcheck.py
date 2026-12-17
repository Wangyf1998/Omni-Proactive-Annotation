"""Small regression suite using throwaway in-memory objects only."""
import copy
import json
import unittest
from derive import ROOT, read, derive, decision

samples=[read(f) for f in sorted((ROOT/"examples").glob("*.json"))]
av={"H04b":{"schema":"av.v1","media":{"start_s":0,"end_s":120},
    "events":[dict(id=key,status="checked",basis_start_s=j,available_s=t) for key,j,t in
              [("V01",7,11.5),("A01",7,11.5),("V04",35,38),("V05",35,40.5),
               ("V06",35,42.1),("S02",35,42.1)]]}}


def accepted_mock():
    e=copy.deepcopy(samples[1])
    e.update(material="recording",split="test",record_id="mock")
    ext={"id":"ext","locator":"mock only","alignment":"identity","available_s":12,"checked":True}
    e["truth"].update(evidence_refs=["ext"],external=[ext])
    r=e["probes"][1]
    r["inquiry"]["standard_ok"]=True
    for a in [r["p"],r["inquiry"]]+r["branches"]:
        a["qa"].update(status="approved",reviewer="unit-test")
    records={"mock":{"schema":"av.v1","media":{"start_s":0,"end_s":30},"events":[]}}
    return e,r,records


class Verify(unittest.TestCase):
    def setUp(self):
        self.e,self.r,self.av=accepted_mock()

    def test_counts(self):
        ins,keys,_,n=derive(samples,av)
        self.assertEqual([len(ins),len(keys),n["pairs"],n["unresolved_or_unusable"]],[23,23,3,2])
        self.assertFalse(derive(samples,av,True)[0])

    def test_no_private_labels(self):
        ins,keys,_,_=derive(samples,av)
        key={a["id"]:a for a in keys}
        for a in ins:
            self.assertEqual(set(a),{"id","media","messages","prompt_at_s","prompt","options"})
            self.assertTrue(all(set(m)=={"role","text","at_s"} and m["at_s"]<=a["prompt_at_s"] for m in a["messages"]))
            self.assertNotIn("H04b",json.dumps(a))
            if key[a["id"]]["task"]=="U":
                self.assertFalse(a["options"])
                self.assertEqual(len([m for m in a["messages"] if m["role"]=="assistant"]),1)

    def test_approved_shuffle(self):
        for i in range(12):
            inp,k,_,_=derive([self.e],self.av,True,str(i))
            self.assertEqual(len(inp),4)
            ik=next(x for x in k if x["task"]=="I")
            choices=next(x for x in inp if x["id"]==ik["id"])["options"]
            self.assertEqual(choices[ik["answer"]["letter"]],self.r["inquiry"]["standard"])

    def test_partial_approval(self):
        self.r["inquiry"]["qa"]["status"]="review"
        self.r["inquiry"]["distractors"].pop()
        _,k,_,_=derive([self.e],self.av,True)
        self.assertEqual([x["task"] for x in k],["P","U","U"])

    def test_wait_and_pending(self):
        self.r["p"].update(sufficient_now=True,delivery_due=False,wait_for="delivery",wait_in_time=True)
        self.assertEqual(decision(self.r),"WAIT")
        self.r["p"]["wait_in_time"]=None
        self.assertEqual(decision(self.r),"REVIEW")

    def test_ask_without_window(self):
        self.r["p"]["ask_window_s"]=None
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            derive([self.e],self.av,True)

    def test_private_leak(self):
        for ref in ["V01","V06"]:
            e=copy.deepcopy(samples[0])
            e["probes"][0]["observed"][0]["refs"]=[ref]
            with self.assertRaisesRegex(ValueError,"prefix leakage"):
                derive([e],av)

    def test_future_reply(self):
        self.r["messages"].append({"at_s":13,"role":"user","text":"late"})
        with self.assertRaisesRegex(ValueError,"future dialogue"):
            derive([self.e],self.av,True)

    def test_equivalent_option(self):
        q=self.r["inquiry"]
        q["distractors"][0]["text"]=q["equivalents"][0]
        with self.assertRaisesRegex(ValueError,"equivalent"):
            derive([self.e],self.av,True)

    def test_invalid_witness(self):
        self.r["p"]["alternatives"][1]["output"]=self.r["p"]["alternatives"][0]["output"]
        with self.assertRaisesRegex(ValueError,"counterexample"):
            derive([self.e],self.av,True)

    def test_pair_without_change(self):
        a,b=self.r["branches"]
        b["gold"]=a["gold"]
        with self.assertRaisesRegex(ValueError,"invalid pair"):
            derive([self.e],self.av,True)

    def test_missing_feedback(self):
        self.r["branches"][0]["needed"]=False
        with self.assertRaisesRegex(ValueError,"U needs"):
            derive([self.e],self.av,True)

    def test_split(self):
        second=dict(self.e,episode_id="other",split="train")
        with self.assertRaisesRegex(ValueError,"crosses splits"):
            derive([self.e,second],self.av,True)


if __name__=="__main__":
    unittest.main(verbosity=2)
