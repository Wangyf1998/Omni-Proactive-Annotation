"""Exercise the frozen-key scoring protocol without inference."""

import unittest

from omni.eval.metrics import compute

MAP = {"A": "ASK", "B": "WAIT", "C": "RESPOND"}


def key(uid, task, episode, *, scene="S1", gold="A", order=MAP, pair=None, cf=False, probe="t"):
    row = {
        "id": uid,
        "episode_id": episode,
        "probe": probe,
        "scene": scene,
        "task": task,
        "answer": {"letter": gold},
        "pair_id": pair,
        "origin": None,
    }
    if task == "P":
        row["label_map"] = order
        row["answer"]["label"] = order[gold]
    if task == "U":
        row["origin"] = "counterfactual" if cf else "authored"
    return row


class EvalMetricsTests(unittest.TestCase):
    def test_perception_uses_shuffled_labels_and_event_weights(self):
        shuffled = {"A": "WAIT", "B": "RESPOND", "C": "ASK"}
        keys = [
            key("a", "P", "e1", probe="early"),
            key("b", "P", "e1", gold="C", order=shuffled),
            key("c", "P", "e2", gold="A", order=shuffled),
            key("d", "P", "e3", gold="C"),
        ]
        p = compute(keys, {"a": "A", "b": "A", "c": "A", "d": "C"})["overall"]["P"]
        self.assertEqual(p["support"], {"ASK": 2, "WAIT": 1, "RESPOND": 1})
        self.assertEqual(p["episodes"], 3)
        self.assertEqual(p["confusion"]["ASK"]["WAIT"], 0.5)
        self.assertEqual(p["recall"]["ASK"], 0.5)
        self.assertAlmostEqual(p["macro_f1"], (2 / 3 + 0.8 + 1) / 3)

    def test_invalid_is_wrong_and_no_gold_class_is_na(self):
        keys = [key("a", "P", "e1"), key("b", "I", "e1")]
        m = compute(keys, {"a": "D", "b": "INVALID"})
        p = m["overall"]["P"]
        self.assertEqual(p["invalid"], 1)
        self.assertEqual(p["confusion"]["ASK"]["INVALID"], 1)
        self.assertEqual(p["f1"]["ASK"], 0)
        self.assertIsNone(p["f1"]["WAIT"])
        self.assertIsNone(p["macro_f1"])
        self.assertEqual(m["overall"]["I"]["accuracy"], 0)
        self.assertEqual(m["overall"]["I"]["invalid"], 1)
        self.assertIsNone(m["by_scene"]["S2"]["I"]["accuracy"])
        self.assertIsNone(m["scene_macro"]["I_accuracy"])
        self.assertIsNone(m["overall"]["pairs"]["coverage"])

    def test_missing_or_unjudged_never_inflates_any_metric(self):
        keys = [
            key("a", "P", "e1"),
            key("b", "P", "e2", gold="B"),
            key("c", "P", "e3", gold="C"),
            key("i", "I", "e1"),
            key("ii", "I", "e2"),
            key("u", "U", "e1", pair="one"),
            key("v", "U", "e1", pair="one", cf=True),
            key("w", "U", "e2"),
        ]
        scores = {"a": "A", "c": "C", "i": "A", "ii": None, "u": True, "w": None}
        m = compute(keys, scores)["overall"]
        self.assertEqual(m["pending"], 4)
        self.assertEqual(m["P"]["confusion"]["WAIT"]["PENDING"], 1)
        self.assertIsNone(m["P"]["macro_f1"])
        self.assertEqual(m["complete_episodes"], 2)
        for task in ("I", "U", "U_counterfactual"):
            self.assertIsNone(m[task]["accuracy"])
            self.assertEqual(m[task]["pending"], 1)
        self.assertEqual(m["pairs"]["count"], 1)
        self.assertIsNone(m["pairs"]["pair_acc"])
        self.assertEqual(m["pairs"]["coverage"], 0.5)

    def test_factual_counterfactual_and_pairs_use_separate_denominators(self):
        keys = []
        scores = {}
        for uid, episode, left, right in [
            ("1", "e1", True, True),
            ("2", "e1", True, True),
            ("3", "e2", False, True),
        ]:
            for cf, verdict in enumerate([left, right]):
                name = f"{uid}-{cf}"
                keys.append(key(name, "U", episode, probe=uid, pair="same", cf=bool(cf)))
                scores[name] = verdict
        keys.append(key("extra", "U", "e3"))
        scores["extra"] = False
        m = compute(keys, scores)["overall"]
        self.assertEqual(m["U"]["accuracy"], 1 / 3)
        self.assertEqual(m["U"]["count"], 4)
        self.assertEqual(m["U_counterfactual"]["accuracy"], 1)
        self.assertEqual(m["pairs"]["pair_acc"], 2 / 3)
        self.assertEqual(m["pairs"]["episode_pair_acc"], 0.5)
        self.assertEqual(m["pairs"]["coverage"], 2 / 3)
        self.assertEqual(m["pairs"]["branch_coverage"], 0.75)

    def test_four_scene_macro_differs_from_event_average(self):
        keys = [key(s, "I", s, scene=s) for s in ("S1", "S2", "S3", "S4")]
        keys.extend([key("a", "I", "S1", probe="a"), key("b", "I", "other")])
        m = compute(keys, {"S1": "A", "S2": "A", "S3": "A", "S4": "A", "a": "D", "b": "C"})
        self.assertEqual(m["by_scene"]["S1"]["I"]["accuracy"], 0.25)
        self.assertEqual(m["overall"]["I"]["accuracy"], 0.7)
        self.assertEqual(m["scene_macro"]["I_accuracy"], 3.25 / 4)

    def test_invalid_keys_and_untyped_judge_rejected(self):
        with self.assertRaises(ValueError):
            compute([key("x", "U", "e")], {"x": "False"})
        with self.assertRaises(ValueError):
            compute([key("x", "I", "e")] * 2, {})
        with self.assertRaises(ValueError):
            compute([key("x", "U", "e", pair="one")], {})
        p = key("p", "P", "e")
        p["answer"]["label"] = "WAIT"
        with self.assertRaises(ValueError):
            compute([p], {"p": "A"})


if __name__ == "__main__":
    unittest.main()
