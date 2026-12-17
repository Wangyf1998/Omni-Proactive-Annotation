"""Run with python -B plans/rl-piu/test_replay.py from the repository root."""

import unittest

from replay import load, replay


class CoffeeTest(unittest.TestCase):
    def setUp(self):
        self.spec, self.row = load()

    def cases(self):
        return {(r["probe_ms"], r["first"]): r for r in replay(self.spec, self.row)}

    def test_all_actions_and_values(self):
        rows = self.cases()
        self.assertEqual(len(rows), 12)
        for ms, values in (
            (139200, [0.9, 0.4, 0.9, 0.0]),
            (141200, [0.9, 0.4, 0.5, 0.5]),
            (142200, [-0.1, -0.1, 0.5, 0.5]),
        ):
            for action, value in zip(["ASK/pour", "ASK/open", "WAIT", "RESPOND"], values):
                r = rows[ms, action]
                self.assertAlmostEqual(r["value"], value)
                self.assertAlmostEqual(r["P_regret"] + (r["I_regret"] or 0), max(values) - value)
                self.assertEqual(r["sampling"], "forced_reference")
                self.assertEqual(len(r["branches"]), 2)

    def test_wait_does_not_forbid_asking(self):
        r = self.cases()[139200, "WAIT"]
        self.assertCountEqual(r["best_actions"], ["WAIT", "ASK"])
        asks = [e["ms"] for e in r["events"] if e.get("action") == "ASK"]
        self.assertEqual(asks, [141200])
        self.assertEqual([b["asks"] for b in r["branches"]], [1, 1])

    def test_shared_feedback_cannot_reveal_the_world(self):
        r = self.cases()[141200, "ASK/open"]
        a, b = r["branches"]
        self.assertEqual(a["feedback"], b["feedback"])
        self.assertEqual(a["answer"], b["answer"])
        self.assertFalse(a["u_eligible"] or b["u_eligible"])
        self.assertEqual((r["P_regret"], r["I_regret"]), (0, 0.5))

    def test_feedback_at_deadline_and_timeout(self):
        rows = self.cases()
        a, b = rows[141200, "ASK/pour"]["branches"]
        self.assertNotEqual(a["feedback"], b["feedback"])
        self.assertNotEqual(a["answer"], b["answer"])
        self.assertTrue(a["u_eligible"] and b["u_eligible"])
        late = rows[142200, "ASK/pour"]
        self.assertFalse(late["i_eligible"])
        self.assertTrue(all(b["feedback"] is None and b["cost"] == 0.1 for b in late["branches"]))

    def test_delay_changes_last_opportunity(self):
        self.spec["simulation"]["feedback_delay_ms"] = 1000
        self.assertEqual(self.cases()[142200, "ASK/pour"]["value"], 0.9)

    def test_effort_is_priced_once(self):
        self.spec["simulation"]["price_per_effort"] = 0.2
        self.assertEqual(self.cases()[139200, "WAIT"]["value"], 0.7)

    def test_invalid_inputs_fail(self):
        for key, value in (("purpose", "train"), ("worlds", self.spec["worlds"][:1])):
            with self.assertRaises(ValueError):
                replay({**self.spec, key: value}, self.row)
        self.spec["task"]["deadline_ms"] = 144200
        with self.assertRaises(ValueError):
            self.cases()


if __name__ == "__main__":
    unittest.main()
