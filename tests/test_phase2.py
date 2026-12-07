import unittest

import pandas as pd

from config.settings import get_settings
from src.preprocessing import entity_resolution as E
from src.preprocessing import standardization as S
from src.validation import checks as V

P = get_settings().processed_dir


def mini_master():
    return pd.DataFrame({"venue_id": ["A", "B", "C"],
                         "canonical_name": ["Eden Gardens", "Eden Park", "Headingley, Leeds"],
                         "city": ["Kolkata", "Auckland", "Leeds"], "country": ["India", "NZ", "England"],
                         "latitude": [22.5, -36.8, 20.0], "longitude": [88.3, 174.7, 75.0],
                         "boundary_avg_m": [70, 65, 68], "pitch_soil_type": ["a", "b", "c"],
                         "pitch_behavior": ["x", "y", "z"], "grass_coverage": ["l", "m", "h"]})


class TestEntityResolution(unittest.TestCase):
    def test_norm_and_city_alias(self):
        self.assertEqual(E.norm("M. Chinnaswamy Stadium"), "m chinnaswamy stadium")
        self.assertEqual(E.norm_city("Bangalore"), "bengaluru")

    def test_venue_exact_and_city_disambiguation(self):
        out = E.resolve_venues([("x", "Eden Gardens|Kolkata", 5), ("x", "Eden Park|Auckland", 3),
                                ("x", "Headingley|Leeds", 2), ("x", "Nowhere Ground|Atlantis", 1)], mini_master())
        status = dict(zip(out.raw_venue, out.status))
        ids = dict(zip(out.raw_venue, out.venue_id))
        self.assertEqual(ids["Eden Gardens|Kolkata"], "A")
        self.assertEqual(ids["Eden Park|Auckland"], "B")
        self.assertEqual(ids["Headingley|Leeds"], "C")
        self.assertEqual(status["Nowhere Ground|Atlantis"], "unmatched")

    def test_wrong_city_fuzzy_not_matched(self):
        out = E.resolve_venues([("x", "Eden Gardenz|Mumbai", 1)], mini_master())
        self.assertNotEqual(out.status.iloc[0], "matched")

    def test_placeholder_geo_flagged(self):
        attrs = E.venue_attributes(mini_master().assign(country=["India", "NZ", "International"]))
        self.assertEqual(attrs.set_index("venue_id").geo_validated.to_dict(), {"A": True, "B": True, "C": False})

    def test_initials_key(self):
        self.assertEqual(E.initials_key("Virat Kohli"), "v kohli")
        self.assertEqual(E.initials_key("Rohit Gurunath Sharma"), "rg sharma")

    def test_overlap_tagging(self):
        child = pd.DataFrame({"uid": ["c1", "c2"], "date": pd.to_datetime(["2020-01-02", "2020-02-01"]),
                              "team1": ["India", "A"], "team2": ["Pakistan", "B"]})
        parent = pd.DataFrame({"uid": ["p1"], "date": pd.to_datetime(["2020-01-03"]),
                               "team1": ["Pakistan"], "team2": ["India"]})
        tags = E.tag_overlaps(child, parent, "t")
        self.assertEqual(tags.found.tolist(), [True, False])
        self.assertEqual(tags.confidence.tolist(), [0.9, 0.0])


class TestChaseLabels(unittest.TestCase):
    def test_labels(self):
        m = pd.DataFrame({"dataset": ["ipl", "ipl", "odi", "ipl"], "uid": list("abcd"),
                          "winner": ["Y", "X", None, None], "inn2_team": ["Y", "Y", "Y", "Y"],
                          "inn1_runs": [150, 150, 200, 100], "inn2_runs": [151, 140, 201, 90],
                          "result": ["win", "win", None, "no result"], "method": [None] * 4})
        out = S.chase_labels(m)
        self.assertEqual(out.chase_success.tolist()[:3], [1.0, 0.0, 1.0])
        self.assertTrue(pd.isna(out.chase_success.iloc[3]))


class TestChecks(unittest.TestCase):
    def test_rec_status(self):
        out = []
        V._rec(out, "d", "c", 0, 10)
        V._rec(out, "d", "c", 2, 10)
        V._rec(out, "d", "c", 2, 10, warn_only=True)
        self.assertEqual([c["status"] for c in out], ["pass", "fail", "warn"])


class TestProcessedOutputs(unittest.TestCase):
    def test_counts(self):
        m = pd.read_pickle(P / "matches.pkl.gz")
        counts = m.groupby("dataset").size().to_dict()
        self.assertEqual(counts, {"ipl": 1243, "odi": 2310, "odi_wc": 241, "t20_wc": 334, "t20i": 1842, "test": 2537})
        self.assertFalse(m.uid.duplicated().any())

    def test_delivery_counts(self):
        expect = {"ipl": 295732, "t20_wc": 76446, "odi": 1229346, "odi_wc": 129397, "t20i": 425119}
        for ds, n in expect.items():
            self.assertEqual(len(pd.read_pickle(P / f"deliveries_{ds}.pkl.gz")), n, ds)

    def test_team_normalisation(self):
        d = pd.read_pickle(P / "deliveries_ipl.pkl.gz")
        names = set(d.batting_team.astype(str))
        self.assertNotIn("Delhi Daredevils", names)
        self.assertNotIn("Kings XI Punjab", names)
        self.assertNotIn("Royal Challengers Bangalore", names)
        self.assertIn("Delhi Capitals", names)

    def test_overlap_counts(self):
        t = pd.read_csv(get_settings().project_root / "data" / "mappings" / "overlap_tags.csv")
        self.assertEqual(int(t[t.relation == "odi_wc in odi"].found.sum()), 202)

    def test_women_matches_excluded_from_odi(self):
        ex = pd.read_csv(get_settings().project_root / "data" / "mappings" / "excluded_women_matches.csv")
        d = pd.read_pickle(P / "deliveries_odi.pkl.gz")
        self.assertEqual(len(ex[ex.dataset == "odi"]), 365)
        self.assertFalse(d.uid.isin(ex.uid).any())
        self.assertGreaterEqual(ex.women_only_names_in_match.min(), 5)

    def test_no_women_rows(self):
        out = get_settings().processed_dir / "men_only"
        df = pd.read_csv(out / "ipl_matches.csv.gz")
        self.assertEqual(set(df.league), {"IPL"})
        self.assertEqual(set(pd.read_csv(out / "t20_wc_matches.csv.gz").competition), {"Men's T20 World Cup"})


if __name__ == "__main__":
    unittest.main()
