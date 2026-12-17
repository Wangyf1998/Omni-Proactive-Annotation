"""No media or credentials: all observers and responses are synthetic."""

import json
import unittest

from omni.trial_dialog import choice_status, interact, render_pair


class TrialDialog(unittest.TestCase):
    def setUp(self):
        self.sent = {}
        self.responses = {
            "perception": dict(
                direct_answer_possible=False, alternative_solution=False, wait_possible=False,
                user_can_supply=True, reason="visible-reference", unresolved_risks=[],
                states=[dict(state="x", output="output1"), dict(state="y", output="output2")],
            ),
            "inquiry": dict(options=["Q", "a", "b", "c"], why=["Y", "why-a", "why-b", "why-c"],
                            equivalent="Q2", minimum="value"),
            "choice_check": {"reasons": ["first", "second", "third", "fourth"]},
            "feedback": dict(template="[VALUE]", value="real-marker", alternate_value="other-marker",
                             feedback_type="authored_from_evidence", support=["e1"]),
            "factual": dict(answer="do-X", facts=["real-marker"], delta="changed", rubric=["X"]),
            "counterfactual": dict(answer="do-Y", facts=["other-marker"],
                                   delta="changed", rubric=["Y"]),
            "exchange_check": dict(
                feedback_needed=True, question_clean=True, feedback_minimal=True,
                feedback_sufficient=True, both_answers_valid=True, counterfactual_valid=True,
                substantive_change=True, counterexamples=[], unresolved_risks=[], reason="because",
            ),
        }

    def trial(self, *, repair=False):
        def respond(role, step, prompt, inputs):
            self.assertNotIn(step, self.sent)
            self.sent[step] = (role, inputs)
            result = self.responses[step]
            if step in ("choice_check", "choice_recheck"):
                result.setdefault("valid_questions", [inputs["options"].index("Q")])
            return result

        return interact(
            respond, "request", {"visual": ["prefix-V"], "audio": ["prefix-A"]},
            "slot-marker", "method-marker", [dict(id="e1", fact="private-marker", modality="video")],
            seed=217, repair=repair,
        )

    def test_seven_requests_are_isolated(self):
        r = self.trial()
        self.assertEqual(r["status"], "pending")
        self.assertEqual(len(self.sent), 7)
        for step, (role, ip) in self.sent.items():
            text = json.dumps(ip)
            self.assertEqual("private-marker" in text, step == "feedback")
            self.assertEqual("slot-marker" in text, step == "inquiry")
            self.assertEqual("method-marker" in text, step == "inquiry")
            self.assertEqual("real-marker" in text, step in {"factual", "exchange_check"})
            self.assertEqual("other-marker" in text, step in {"counterfactual", "exchange_check"})
            self.assertEqual("do-X" in text, step == "exchange_check")
            self.assertEqual("do-Y" in text, step == "exchange_check")
            self.assertEqual(role == "critic", step in {"perception", "choice_check", "exchange_check"})
        self.assertEqual(set(self.sent["perception"][1]), {"goal", "visible"})
        self.assertEqual(set(self.sent["choice_check"][1]), {"goal", "visible", "options"})
        self.assertEqual(set(self.sent["feedback"][1]), {"question","minimum","visible","evidence"})
        self.assertEqual(self.sent["feedback"][1]["minimum"], "value")
        self.assertEqual(self.sent["feedback"][1]["visible"], self.sent["perception"][1]["visible"])
        self.assertEqual(self.sent["inquiry"][1]["possibilities"], ["x", "y"])
        self.assertNotIn("output1", json.dumps(self.sent))
        self.assertEqual(set(self.sent["factual"][1]), {"goal", "visible", "question", "feedback"})
        self.assertEqual(set(self.sent["counterfactual"][1]), set(self.sent["factual"][1]))
        i = r["i"]
        self.assertEqual(i["options"][i["correct"]], "Q")
        self.assertEqual(i["why"][i["correct"]], "Y")
        self.assertEqual(i["options"], self.sent["choice_check"][1]["options"])
        self.assertEqual(r["u"]["answer"], "do-X")
        self.assertEqual(r["alternative"]["answer"], "do-Y")
        self.assertIs(r["alternative"]["synthetic"], True)

    def test_controls_stop_before_authoring(self):
        for field, expected in (("direct_answer_possible", "ANSWER"), ("wait_possible", "WAIT"),
                                ("alternative_solution", "ANSWER")):
            with self.subTest(field=field):
                self.sent.clear()
                self.responses["perception"][field] = True
                result = self.trial()
                self.assertEqual(result["p"]["answer"], expected)
                self.assertEqual(result["status"], "control")
                self.assertEqual(set(self.sent), {"perception"})
                self.responses["perception"][field] = False

    def test_uncertain_perception_is_not_ask(self):
        self.responses["perception"]["unresolved_risks"] = ["uncertain"]
        self.assertEqual(self.trial()["p"]["answer"], "REVIEW")
        self.assertEqual(len(self.sent), 1)

    def test_states_must_change_the_delivery(self):
        self.responses["perception"]["states"][1]["output"] = "output1"
        self.assertEqual(self.trial()["status"], "review")
        self.assertEqual(len(self.sent), 1)

    def test_no_feedback_for_ambiguous_choices(self):
        self.responses["choice_check"]["valid_questions"] = [0, 3]
        self.assertEqual(self.trial()["status"], "review")
        self.assertEqual(len(self.sent), 3)

    def test_choice_status_does_not_conflate_absent_and_empty(self):
        for votes, expected in (([], "none_valid"), ([0,0], "invalid_response"),
                                ([0,1],"multiple_valid"),([1],"different_choice"),([0],"unique")):
            self.assertEqual(choice_status(dict(valid_questions=votes, reasons=["a"]*4),0),expected)

    def test_pair_is_rendered_from_one_literal_pattern(self):
        r = self.responses["feedback"]
        r.update(template="已经加了[VALUE]勺。",value="一",alternate_value="两")
        self.assertEqual(render_pair(r), ("已经加了一勺。","已经加了两勺。"))
        for changes in (dict(template="two [VALUE][VALUE]"),dict(template="unrelated"),
                        dict(value="两。"),dict(value="[VALUE]"),dict(value="A\nb")):
            self.assertIsNone(render_pair(dict(r, **changes)))
        r["template"]="no slot"
        self.assertEqual(self.trial()["checks"]["flags"], ["invalid_feedback_pair"])
        self.assertNotIn("factual", self.sent)

    def enable_repair(self):
        self.responses["inquiry_repair"] = dict(self.responses["inquiry"], options=["Q","x","y","z"])
        self.responses["choice_recheck"] = dict(self.responses["choice_check"])

    def test_one_repair_with_fresh_blind_review(self):
        self.enable_repair()
        old = self.responses["choice_check"]
        old.update(valid_questions=[0, 1, 2, 3], reasons=["review-marker"] * 4)
        result = self.trial(repair=True)
        self.assertEqual(len(self.sent), 9)
        self.assertEqual(result["status"], "pending")
        log = result["checks"]["inquiry_repair"]
        self.assertEqual(log["count"], 1)
        self.assertEqual(log["reason"], "multiple_valid_questions")
        self.assertEqual(log["original_choice_check"], old)
        self.assertEqual(log["original_inquiry"]["options"], self.sent["choice_check"][1]["options"])
        self.assertEqual(log["outcome"], "unique")
        self.assertEqual(self.sent["inquiry_repair"][1], dict(self.sent["inquiry"][1], fixed_question="Q"))
        self.assertEqual(self.sent["choice_recheck"][0], "critic")
        self.assertEqual(set(self.sent["choice_recheck"][1]), {"goal", "visible", "options"})
        self.assertEqual(result["i"]["options"], self.sent["choice_recheck"][1]["options"])
        self.assertEqual(self.sent["feedback"][1]["question"], "Q")
        for step, (_, ip) in self.sent.items():
            self.assertNotIn("review-marker", json.dumps(ip))
            self.assertEqual("private-marker" in json.dumps(ip), step == "feedback")

    def test_invalid_shape_is_repaired_once_before_first_vote(self):
        self.enable_repair()
        self.responses["inquiry"]["why"] = []
        result = self.trial(repair=True)
        self.assertEqual(result["status"], "pending")
        self.assertNotIn("choice_check", self.sent)
        self.assertIn("choice_recheck", self.sent)
        self.assertEqual(len(self.sent), 8)
        log = result["checks"]["inquiry_repair"]
        self.assertEqual(log["reason"], "invalid_inquiry")
        self.assertEqual(log["original_draft"]["why"], [])
        self.assertIsNone(log["original_choice_check"])

    def test_repair_never_reopens_invalid_or_disputed_tasks(self):
        self.responses["inquiry"]["insufficient"] = True
        self.assertEqual(self.trial(repair=True)["status"], "rejected")
        self.assertEqual(len(self.sent), 2)
        self.responses["inquiry"].pop("insufficient")
        for votes in ([], [0], [0, 0], [0, 1, 2, 3, 4], [True, 2]):
            with self.subTest(votes=votes):
                self.sent.clear()
                self.responses["choice_check"]["valid_questions"] = votes
                result = self.trial(repair=True)
                self.assertEqual(result["checks"]["inquiry_repair"]["count"], 0)
                self.assertNotIn("inquiry_repair", self.sent)
        self.sent.clear()
        self.responses["choice_check"].update(valid_questions=list(range(4)), insufficient=True)
        self.assertEqual(self.trial(repair=True)["status"], "review")
        self.assertNotIn("inquiry_repair", self.sent)

    def test_no_reroll_for_same_options(self):
        self.enable_repair()
        self.responses["choice_check"]["valid_questions"] = list(range(4))
        self.responses["inquiry_repair"]["options"] = ["Q", "B?", "A", "c"]
        result = self.trial(repair=True)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["checks"]["inquiry_repair"]["outcome"], "unchanged_options")
        self.assertNotIn("choice_recheck", self.sent)
        self.assertNotIn("feedback", self.sent)

    def test_repair_cannot_repeat_after_failed_recheck(self):
        self.enable_repair()
        for step in ("choice_check", "choice_recheck"):
            self.responses[step]["valid_questions"] = list(range(4))
        result = self.trial(repair=True)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["checks"]["inquiry_repair"]["outcome"], "disagreement")
        self.assertEqual(len(self.sent), 5)
        self.assertNotIn("feedback", self.sent)

    def test_reject_invented_reference_before_delivery(self):
        self.responses["feedback"]["support"] = ["missing"]
        self.assertEqual(self.trial()["status"], "rejected")
        self.assertEqual(len(self.sent), 4)

    def test_recorded_reply_requires_speech(self):
        self.responses["feedback"]["feedback_type"] = "recorded_requested"
        self.assertEqual(self.trial()["status"], "review")
        self.assertEqual(len(self.sent), 4)

    def test_different_strings_do_not_prove_use(self):
        self.responses["exchange_check"]["substantive_change"] = False
        result = self.trial()
        self.assertEqual(result["status"], "review")
        self.assertIn("substantive_change", result["checks"]["flags"])
        self.assertIn("alternative", result)

    def test_identical_branches_cannot_pass_on_critic_opinion(self):
        self.responses["counterfactual"]["answer"] = "do-X。"
        result = self.trial()
        self.assertEqual(result["status"], "review")
        self.assertIn("identical_outputs", result["checks"]["flags"])

    def test_missing_or_malformed_observer_fields_fail_closed(self):
        self.responses["perception"]["wait_possible"] = 0
        self.assertEqual(self.trial()["status"], "review")
        self.assertEqual(len(self.sent), 1)
