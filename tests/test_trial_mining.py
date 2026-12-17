"""Only synthetic event windows and fake model replies."""

from unittest import TestCase
from unittest.mock import Mock

from omni import pilot
from omni.trial_api import TrialFailure
from omni.trial_mining import event_index, iter_picks, pool_groups


def row(n, scene="S4"):
    return dict(id=f"{scene}-{n}", stratum=scene, source=dict(dataset="d", video=f"v{n}"),
                start=10, end=30,
                events=[[8, 9, "action", "outside"], [9, 11, "action", "partial"],
                        [12, 13, "action", "complete"], [14, 15, "action", "at-limit"],
                        [14.001, 16, "action", "valid"], [28, 31, "action", "partial"]])


def pick(key, **kw):
    return dict(window=key, events=["e2"], **kw)


class TrialMiningTests(TestCase):
    def test_preserves_first_draw_even_when_s4_runs_first(self):
        scenes = ("S4", "S3", "S2", "S1")
        pool = [row(n, s) for s in scenes for n in range(105)]
        pool += [dict(r, id=r["id"]+"-copy") for r in pool[:90]]
        groups = pool_groups(pool, scenes)
        self.assertEqual(pool_groups(list(reversed(pool)), scenes), groups)
        seen = set()
        for s in scenes:
            available = [r for r in pool if r["stratum"] == s and r["source"]["video"] not in seen]
            first = pilot.sample(available, 16, "isolated-trial-01-" + s)
            self.assertEqual([groups[s][f"w{i}"] for i in range(16)], first)
            seen.update(r["source"]["video"] for r in first)
        videos = [r["source"]["video"] for group in groups.values() for r in group.values()]
        self.assertEqual(len(videos), len(set(videos)))
        self.assertEqual(len(groups["S4"]), 48)
        self.assertEqual(len(videos), 96)

    def test_clipped_and_dropped_boundaries(self):
        events = event_index(row(0))
        self.assertEqual([e["id"] for e in events], ["e1", "e2", "e3", "e4", "e5"])
        self.assertEqual([e["id"] for e in events if e.get("clipped")], ["e1", "e5"])
        self.assertEqual(events[1], dict(id="e2", start=2, end=3, kind="action", text="complete"))

    def test_empty_first_batch_then_exhaustion_then_short_final_batch(self):
        group = {f"w{i}": row(i) for i in range(35)}
        call = Mock(side_effect=[{"picks":[]}, {"picks":[pick("w16"), pick("w19")]},
                                 {"picks":[pick("w32")]}])
        log = []
        it = iter_picks("S4", group, call, log)
        self.assertEqual(call.call_count, 0)
        self.assertEqual(next(it)[0], "w16")
        self.assertEqual(next(it)[0], "w19")
        self.assertEqual(call.call_count, 2)
        self.assertEqual([p[0] for p in it], ["w32"])
        self.assertEqual([c.args[1] for c in call.call_args_list], ["mine", "mine_2", "mine_3"])
        self.assertEqual([l["windows"] for l in log], [16,16,3])
        self.assertEqual([l["eligible"] for l in log], [0,2,1])
        self.assertEqual(log[1]["unknown"], 2)

    def test_first_result_is_lazy_and_single_batch_elsewhere(self):
        group = {f"w{i}": row(i) for i in range(48)}
        for scene in ("S1","S2","S3","S4"):
            call = Mock(return_value={"picks":[pick("w0")]})
            it = iter_picks(scene, group, call, [])
            self.assertEqual(next(it)[0], "w0")
            if scene != "S4":
                self.assertEqual(list(it), [])
            self.assertEqual(call.call_count, 1)
            self.assertEqual(len(call.call_args.args[3]["windows"]), 16)

    def test_interval_precheck_uses_earliest_bound_and_millisecond_margin(self):
        group = {f"w{i}": row(i) for i in range(3)}
        picks = [pick("w0", context=["e2"], trigger="e4", deadline="e3"),
                 pick("w1", context=["e2"], trigger="e4"),
                 pick("w2", context=["e2"], first_leak="e3")]
        log = []
        it = iter_picks("S2", group, Mock(return_value={"picks":picks}), log)
        self.assertEqual([p[0] for p in it], ["w1"])
        self.assertEqual(log[0]["too_short"], 2)
        self.assertEqual(log[0]["unknown"], 0)

    def test_unknown_boundaries_stay_unknown(self):
        group = {f"w{i}": row(i) for i in range(3)}
        picks = [pick("w0", context=["e1"], trigger="e2"),
                 pick("w1", context=["e2"], deadline="e5"),
                 pick("w2", context=["e2"], trigger=None)]
        log = []
        candidates = list(iter_picks("S1", group, Mock(return_value={"picks":picks}), log))
        self.assertEqual(len(candidates), 3)
        self.assertEqual(log[0]["unknown"], 3)

    def test_scope_dedup_and_bad_responses(self):
        group = {"w0": row(0), "w1": row(1)}
        picks = [pick("w0"), pick("w0"), pick("w1", context=["e0"])]
        log = []
        self.assertEqual(len(list(iter_picks("S1", group, Mock(return_value={"picks":picks}), log))), 1)
        self.assertEqual(log[0]["invalid"], 2)
        with self.assertRaises(TrialFailure):
            list(iter_picks("S1", group, Mock(return_value={"picks":None}), []))
        self.assertFalse(list(iter_picks("S4", {}, Mock(side_effect=AssertionError), [])))
