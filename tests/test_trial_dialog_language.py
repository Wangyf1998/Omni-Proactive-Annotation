"""Exercise both language routes using synthetic observations and local replies."""

import json
import unittest
from unittest.mock import Mock

from omni.trial_dialog import interact
from tests import test_trial_dialog


class TrialDialogLanguage(unittest.TestCase):
    def run_dialog(self, language, mode):
        fixture = test_trial_dialog.TrialDialog()
        fixture.setUp()
        if mode == "multiple":
            fixture.enable_repair()
            fixture.responses["choice_check"]["valid_questions"] = [0, 1, 2, 3]
        elif mode == "invalid":
            fixture.enable_repair()
            fixture.responses["inquiry"]["why"] = []
        elif mode == "uncertain":
            fixture.responses["perception"].pop("reason")
        sent = {}

        def respond(role, step, prompt, inputs):
            self.assertNotIn(step, sent)
            sent[step] = (role, prompt, inputs)
            reply = fixture.responses[step]
            if step in ("choice_check", "choice_recheck"):
                reply.setdefault("valid_questions", [inputs["options"].index("Q")])
            return reply

        result = interact(
            respond, "request", {"visual": ["switch"], "audio": ["spoken report"]},
            "duration", "test", [{"id": "e1", "fact": "private-hum", "modality": "audio"}],
            seed=217, repair=True, language=language,
        )
        return result, sent

    def test_language_changes_only_prompts_including_both_repair_paths(self):
        for mode, count in (("normal", 7), ("invalid", 8), ("multiple", 9)):
            with self.subTest(mode=mode):
                en, prompts = self.run_dialog("en", mode)
                zh, chinese = self.run_dialog("zh", mode)
                self.assertEqual(en["status"], "pending")
                self.assertEqual(en, zh)
                self.assertEqual(len(prompts), count)
                self.assertEqual(prompts.keys(), chinese.keys())
                for step, (role, text, inputs) in prompts.items():
                    self.assertNotRegex(text, r"[\u4e00-\u9fff]")
                    self.assertRegex(chinese[step][1], r"[\u4e00-\u9fff]")
                    self.assertEqual((role, inputs), (chinese[step][0], chinese[step][2]))
                    self.assertEqual("private-hum" in json.dumps(inputs), step == "feedback")
                self.assertIn("authored_from_evidence", prompts["feedback"][1])
                self.assertIn("[VALUE]", prompts["feedback"][1])
                self.assertIn("sound", prompts["perception"][1])
                if mode == "multiple":
                    self.assertIn("fixed_question", prompts["inquiry_repair"][1])
                    self.assertEqual(prompts["inquiry_repair"][2]["fixed_question"], "Q")

    def test_uncertainty_keeps_review_and_localizes_fallback(self):
        result, sent = self.run_dialog("en", "uncertain")
        self.assertEqual(set(sent), {"perception"})
        self.assertEqual(result["p"]["answer"], "REVIEW")
        self.assertNotRegex(result["p"]["reason"], r"[\u4e00-\u9fff]")

    def test_invalid_language_does_not_send_anything(self):
        call = Mock()
        with self.assertRaises(ValueError):
            interact(call, "goal", {}, "slot", "method", [], seed=1, language="fr")
        call.assert_not_called()
