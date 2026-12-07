import unittest

from backend.services import analytics_service as A
from backend.services import chase_service as CH
from backend.services import datasets_service as D
from backend.services import lab_service as L
from backend.services import prediction_service as PS
from backend.services import compare_service as C


def has(test, obj, keys, where):
    for k in keys:
        test.assertIn(k, obj, f"{where} missing '{k}'")


class TestContract(unittest.TestCase):
    def test_overview(self):
        d = D.overview()
        has(self, d, ["datasets", "health", "overlap", "chase_labels", "cross_format_summary"], "overview")
        has(self, d["datasets"]["ipl"], ["matches", "deliveries", "date_min", "teams", "batters", "bowlers", "venues_raw"], "overview.ipl")
        has(self, d["chase_labels"]["ipl"], ["rate", "valid"], "chase_labels")

    def test_ball_sections(self):
        need = {"overview": ["matches", "deliveries", "missing_share", "date_min", "duplicate_rows"],
                "matches": ["matches_per_season", "top_teams", "result_distribution", "toss_decision"],
                "innings": ["score_hist", "score_boxplot", "mean_score_by_season", "score_summary"],
                "batting": ["top_runs", "scatter", "strike_rate_hist", "innings_runs_hist", "dismissal_types", "min_balls", "qualified_batters"],
                "bowling": ["top_wickets", "scatter", "economy_hist", "wicket_types", "wickets_per_innings_hist"],
                "match_relative": ["top_relative_runs", "min_innings", "players"],
                "venues": ["matches_total", "top_scoring", "venues_with_validated_boundaries"],
                "chase": ["chases", "success_rate", "by_target_bin", "by_season"]}
        for fmt in ("ipl", "odi", "odi_wc", "t20i", "t20_wc"):
            for sec, keys in need.items():
                has(self, A.section(fmt, sec), keys, f"{fmt}.{sec}")
            self.assertEqual(sorted(A.section(fmt, "innings")["score_hist"]), ["1", "2"])
            has(self, A.section(fmt, "over_progression")[0], ["innings", "over", "runs", "wickets", "cum_runs"], "over_progression")
            has(self, A.section(fmt, "phases")[0], ["phase", "innings", "run_rate", "boundary_pct", "dot_pct", "wickets_per_over"], "phases")
            has(self, A.section(fmt, "trends")[0], ["season", "run_rate", "boundary_pct", "six_per_match", "dot_pct", "wickets_per_match"], "trends")

    def test_test_eda(self):
        d = A.section("test", "eda")
        has(self, d, ["matches_per_decade", "draw_rate_by_decade", "result_distribution", "matches_by_country", "team_win_rate", "innings_scores",
                      "batting", "bowling", "partnerships", "fall_of_wickets", "match_relative", "toss_winner_wins_match"], "test.eda")
        has(self, d["partnerships"], ["by_wicket", "hist", "top"], "partnerships")

    def test_chase(self):
        for fmt in ("ipl", "t20i", "t20_wc", "odi", "odi_wc"):
            s = CH.stats(fmt)
            has(self, s, ["chases", "successful", "failed", "success_rate", "states_total", "over_end_states", "target_hist", "by_target", "by_rrr",
                          "by_wickets_remaining", "by_balls_remaining", "by_crr", "by_phase", "by_season", "heatmap_rrr_wickets",
                          "heatmap_target_progress", "rrr_curve_by_checkpoint", "checkpoint_summary", "feature_distribution_by_outcome", "by_venue", "by_team"], f"chase.{fmt}")
            has(self, s["by_target"][0], ["tbin", "n", "rate"], "by_target")
            has(self, s["heatmap_rrr_wickets"][0], ["rrr", "wickets_remaining", "n", "rate"], "heat")
            has(self, s["by_venue"], ["note", "venues", "mapped_chase_share", "rows"], "by_venue")
            c = CH.comparison(fmt)
            r = c["over_end_all"]
            has(self, r, ["split", "class_balance_test", "models"], "comparison")
            m = r["models"]["logistic_regression"]
            has(self, m, ["at_0.5", "roc_curve", "pr_curve", "calibration", "brier", "log_loss", "roc_auc", "pr_auc"], "comparison model")
            has(self, m["at_0.5"]["confusion"], ["tn", "fp", "fn", "tp"], "confusion")
            i = CH.impact(fmt)
            has(self, i, ["permutation_importance_auc_drop", "logistic_regression_standardised_coefficients_by_scope", "decision_tree_importance_by_scope",
                          "random_forest_importance_by_scope", "sensitivity_probability_vs_runs_scored", "notes", "production_model"], "impact")
        p = CH.predict("ipl", target=170, runs_scored=80, wickets_lost=3, overs=10.0)
        has(self, p, ["success_probability", "failure_probability", "model", "situation", "calibration", "what_if_scenarios", "global_feature_importance",
                      "similar_states", "caveats", "format"], "predict")
        has(self, p["calibration"], ["test_ece", "test_brier", "test_roc_auc", "test_chases", "note"], "calibration")
        has(self, p["similar_states"], ["matches", "neighbourhood_success_rate"], "similar")
        has(self, CH.situation("ipl", 170, 80, 3, 60), ["state", "matched_chases", "empirical_success_rate", "note", "distribution"], "situation")

    def test_lab(self):
        f = L.fim_results()
        has(self, f, ["seed", "comparison", "memory", "scalability", "sensitivity", "rules"], "fim")
        has(self, f["rules"]["C_chase_ipl"], ["scatter", "top_by_lift", "frequent_itemsets", "closed", "maximal", "rules", "strong_rules", "non_redundant"], "fim.rules")
        c = L.saved("classification", "next_ball_wicket_ipl")
        has(self, c, ["rows", "split", "class_balance_test", "unavailable_models", "models"], "clf")
        has(self, c["models"]["decision_tree_gini"], ["tree_text", "importance"], "clf.tree")
        r = L.saved("regression", "first_innings_total_ipl_over10")
        has(self, r["models"]["ridge"], ["mae", "rmse", "mse", "r2", "actual_vs_predicted", "residual_hist", "residual_edges", "mae_by_score_quartile"], "reg")
        k = L.saved("clustering", "batters_ipl")
        has(self, k, ["features", "chosen_k", "k_selection", "algorithms", "profiles", "pca", "dendrogram"], "clu")
        has(self, k["profiles"], ["z_means", "sizes", "representatives"], "clu.profiles")
        g = L.ga_results()
        has(self, g, ["problem", "ga", "baselines", "differential_evolution", "trace_generation0", "schema_analysis"], "ga")
        has(self, g["ga"], ["curve_best_mean", "curve_mean_fitness", "diversity", "best_xi", "best_fitness_mean", "best_fitness_std"], "ga.ga")
        has(self, g["schema_analysis"]["schemas"][0], ["schema", "order", "defining_length", "generation0", "trace_mean_over_100_runs"], "schema")
        l = L.lcs_results()
        has(self, l, ["environment", "baselines_test_ratio_of_optimal", "bucket_brigade", "xcs"], "lcs")
        has(self, l["bucket_brigade"]["runs"][0], ["curve", "trace", "rules"], "bb")
        has(self, l["xcs"]["runs"][0], ["curve", "trace", "rules"], "xcs")

    def test_comparison_and_prediction(self):
        has(self, C.compare_players(["V Kohli"], "ipl"), ["players", "min_balls_for_ranking", "note"], "players")
        has(self, C.format_comparison(), ["summary", "tests", "run_rate_by_season", "notes"], "formats")
        cat = PS.catalogue()
        for t in cat.values():
            has(self, t, ["datasets", "fields"], "catalogue")
            has(self, t["fields"], ["inputs", "optional"], "fields")


if __name__ == "__main__":
    unittest.main()
