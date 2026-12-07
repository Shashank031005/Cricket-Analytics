REGRESSION_PLAN = {"ipl": (6, 10, 15), "t20i": (6, 10, 15), "t20_wc": (10,), "odi": (10, 20, 30, 40), "odi_wc": (20, 30)}
INDEX = {
    "classification": ["high_first_innings_total_ipl_over10", "high_first_innings_total_t20i_over10", "high_first_innings_total_odi_over30", "next_ball_wicket_ipl",
                       "batter_30plus_ipl", "ipl_match_outcome_batting_first_wins", "test_draw_after_first_innings"],
    "regression": [f"first_innings_total_{ds}_over{n}" for ds, ov in REGRESSION_PLAN.items() for n in ov] + ["batter_innings_runs_ipl", "batter_innings_runs_t20i"],
    "clustering": ["batters_ipl", "batters_t20i", "batters_odi", "bowlers_ipl", "bowlers_t20i", "bowlers_odi", "teams_ipl_seasons", "innings_ipl", "chase_states_ipl"],
}
FIXED = ["frequent_itemsets/results.json", "genetic_algorithm/results.json", "lcs/results.json"] + \
        [f"chase_success/{ds}_comparison.json" for ds in ("ipl", "t20i", "t20_wc", "odi", "odi_wc")]
