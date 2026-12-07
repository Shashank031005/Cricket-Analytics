import unittest

import numpy as np
import pandas as pd

from config.settings import get_settings
from src.chase_success import predictor as P
from src.chase_success import snapshot_builder as SB
from src.mining.common.splits import chrono_group_split

S = get_settings()


class TestChaseStates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = {ds: SB.load_states(ds) for ds in SB.FORMAT_LABEL}

    def test_state_arithmetic_has_no_future_information(self):
        for ds, st in self.states.items():
            self.assertTrue(((st.target - st.runs_scored) == st.runs_remaining).all(), ds)
            self.assertTrue(((st.wickets_lost + st.wickets_remaining) == 10).all(), ds)
            self.assertTrue((st.runs_remaining > 0).all() and (st.balls_remaining > 0).all(), ds)

    def test_cumulative_runs_never_decrease_within_a_chase(self):
        st = self.states["ipl"].sort_values(["uid", "balls_elapsed"])
        self.assertTrue((st.groupby("uid").runs_scored.diff().dropna() >= 0).all())
        self.assertTrue((st.groupby("uid").wickets_lost.diff().dropna() >= 0).all())

    def test_label_constant_within_match_and_binary(self):
        for ds, st in self.states.items():
            self.assertTrue((st.groupby("uid").chase_success.nunique() == 1).all(), ds)
            self.assertEqual(set(st.chase_success.unique()), {0, 1})

    def test_chronological_grouped_split_disjoint(self):
        oe = SB.over_end(self.states["t20i"])
        tr, va, te = chrono_group_split(oe, "match_date", "uid")
        self.assertFalse(set(oe.uid[tr]) & set(oe.uid[te]))
        self.assertFalse(set(oe.uid[tr]) & set(oe.uid[va]))
        self.assertLessEqual(oe.match_date[tr].max(), oe.match_date[te].min())

    def test_checkpoints_distinct(self):
        for fmt in ("T20", "ODI"):
            values = list(SB.checkpoints(fmt).values())
            self.assertEqual(len(values), len(set(values)))

    def test_no_chase_includes_test_cricket(self):
        self.assertEqual(set(self.states), {"ipl", "t20i", "t20_wc", "odi", "odi_wc"})


class TestPredictor(unittest.TestCase):
    def test_probability_in_range_for_all_formats(self):
        cases = {"ipl": (180, 90, 3, 10.0), "t20i": (160, 80, 4, 10.0), "t20_wc": (170, 60, 2, 8.0),
                 "odi": (300, 120, 2, 25.0), "odi_wc": (280, 100, 3, 20.0)}
        for ds, (t, r, w, o) in cases.items():
            res = P.predict(ds, t, r, w, overs=o)
            self.assertTrue(0 < res["success_probability"] < 1)
            self.assertAlmostEqual(res["success_probability"] + res["failure_probability"], 1.0, places=3)

    def test_monotonic_in_runs_and_wickets(self):
        a = P.predict("ipl", 180, 70, 3, overs=10.0)["success_probability"]
        b = P.predict("ipl", 180, 100, 3, overs=10.0)["success_probability"]
        c = P.predict("ipl", 180, 70, 6, overs=10.0)["success_probability"]
        self.assertGreater(b, a)
        self.assertLess(c, a)

    def test_invalid_states_rejected(self):
        bad = [dict(target=150, runs_scored=150, wickets_lost=2, overs=10), dict(target=150, runs_scored=50, wickets_lost=-1, overs=10),
               dict(target=150, runs_scored=50, wickets_lost=10, overs=10), dict(target=150, runs_scored=50, wickets_lost=2, overs=20),
               dict(target=150, runs_scored=50, wickets_lost=2, overs=10.7), dict(target=0, runs_scored=0, wickets_lost=0, overs=5),
               dict(target=150, runs_scored=500, wickets_lost=2, overs=5), dict(target=150, runs_scored=-5, wickets_lost=2, overs=5)]
        for kw in bad:
            with self.assertRaises(P.InvalidState, msg=str(kw)):
                P.predict("ipl", **kw)

    def test_overs_limit_is_format_specific(self):
        with self.assertRaises(P.InvalidState):
            P.predict("t20i", 150, 60, 2, overs=20.0)
        self.assertTrue(0 < P.predict("odi", 300, 100, 2, overs=30.0)["success_probability"] < 1)

    def test_similar_states_returned(self):
        res = P.predict("ipl", 180, 90, 3, overs=10.0)["similar_states"]
        self.assertEqual(len(res["matches"]), 5)
        self.assertIn(res["matches"][0]["result"], ("chase successful", "chase failed"))

    def test_saved_model_reloads_with_metadata(self):
        for ds in SB.FORMAT_LABEL:
            meta = P.load(ds)["meta"]
            self.assertEqual(meta["features"], SB.FEATURES)
            self.assertIn("ece", meta["test_metrics"])


if __name__ == "__main__":
    unittest.main()
