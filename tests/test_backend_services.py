import unittest

from backend.services import analytics_service as A
from backend.services import chase_service as CH
from backend.services import compare_service as C
from backend.services import datasets_service as D
from backend.services import lab_service as L
from backend.services import prediction_service as PS
from backend.services.common import BadRequest, NotFound
from src.chase_success.predictor import InvalidState


class TestServices(unittest.TestCase):
    def test_inventory_and_overview(self):
        self.assertEqual(len(D.inventory()), 7)
        ov = D.overview()
        self.assertEqual(ov["health"]["fail"], 0)
        self.assertIn("ipl", ov["datasets"])

    def test_analytics_sections_and_filters(self):
        self.assertEqual(A.section("ipl", "trends", season_from=2020)[0]["season"], 2020)
        with self.assertRaises(BadRequest):
            A.section("ipl", "nope")
        with self.assertRaises(BadRequest):
            A.section("test", "batting")
        self.assertIn("partnerships", A.section("test", "eda"))

    def test_player_and_team_comparison(self):
        res = C.compare_players(["V Kohli", "RG Sharma"], "ipl")
        self.assertEqual(len(res["players"]), 2)
        self.assertTrue(all(p["sample_ok"] for p in res["players"]))
        self.assertGreater(C.compare_teams(["Mumbai Indians"], "ipl")["teams"][0]["innings"], 100)
        with self.assertRaises(BadRequest):
            C.compare_players([], "ipl")

    def test_venue_attributes_withheld_when_unvalidated(self):
        rows = C.venue_compare([v["venue_id"] for v in C.venue_list("odi")[:10]], "odi")["venues"]
        for r in rows:
            if not r["validated"]["geography"]:
                self.assertNotIn("latitude", r)
            if not r["validated"]["boundaries"]:
                self.assertNotIn("boundary_avg_m", r)

    def test_fim_live_run_matches_saved_algorithms(self):
        a = L.fim_run("A_innings_ipl", "apriori", 0.1, 0.6)
        b = L.fim_run("A_innings_ipl", "fp_growth", 0.1, 0.6)
        self.assertEqual(a["itemsets"], b["itemsets"])
        with self.assertRaises(BadRequest):
            L.fim_run("A_innings_ipl", "nope", 0.1, 0.6)
        with self.assertRaises(BadRequest):
            L.fim_run("A_innings_ipl", "apriori", 0.0001, 0.6)

    def test_clustering_and_ga_live(self):
        self.assertEqual(L.cluster_run("teams_ipl_seasons", "kmeans", 3)["metrics"]["clusters"], 3)
        res = L.ga_run(generations=10, population=20)
        self.assertEqual(len(res["best_xi"]), 11)
        with self.assertRaises(BadRequest):
            L.ga_run(generations=1)

    def test_saved_results_listing(self):
        self.assertIn("next_ball_wicket_ipl", L.saved("classification"))
        with self.assertRaises(NotFound):
            L.saved("classification", "missing_task")

    def test_chase_endpoints(self):
        self.assertEqual(len(CH.formats()), 5)
        self.assertTrue(0 < CH.predict("t20i", target=170, runs_scored=60, wickets_lost=2, overs=8.0)["success_probability"] < 1)
        with self.assertRaises(InvalidState):
            CH.predict("t20i", target=170, runs_scored=170, wickets_lost=2, overs=8.0)
        self.assertIsNotNone(CH.stats("odi")["success_rate"])
        self.assertEqual(len(CH.examples("ipl", limit=3)["rows"]), 3)
        with self.assertRaises(BadRequest):
            CH.stats("test")

    def test_prediction_studio(self):
        cat = PS.catalogue()
        self.assertEqual(set(cat), {"first_innings_total", "test_draw", "batter_30plus"})
        out = PS.predict("first_innings_total", "t20i_over10", "ridge", {"runs": 80, "wickets": 2})
        self.assertGreater(out["prediction"], 80)
        with self.assertRaises(BadRequest):
            PS.predict("first_innings_total", "t20i_over10", "ridge", {"runs": 9999, "wickets": 2})
        with self.assertRaises(BadRequest):
            PS.predict("first_innings_total", "t20i_over10", "ridge", {"wickets": 2})
        with self.assertRaises(BadRequest):
            PS.predict("nope", "x", "y", {})


try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi not installed in this environment")
class TestApi(unittest.TestCase):
    def test_http_endpoints(self):
        from backend.main import app
        c = TestClient(app)
        self.assertEqual(c.get("/api/health").json(), {"status": "ok"})
        self.assertEqual(len(c.get("/api/datasets").json()), 7)
        r = c.post("/api/chase/predict", json={"format": "ipl", "target": 180, "runs_scored": 180, "wickets_lost": 1, "overs": 10})
        self.assertEqual(r.status_code, 422)


if __name__ == "__main__":
    unittest.main()
