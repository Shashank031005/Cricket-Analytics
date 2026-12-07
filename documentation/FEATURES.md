# Feature dictionary

| feature | level | definition | source | availability | safe for |
|---|---|---|---|---|---|
| runs_scored | chase state | Cumulative runs of the chasing team after the delivery/over | deliveries (innings 2) | known at the state | chase, LCS |
| target | chase state | Runs needed to win: first-innings total + 1 (recorded target for IPL/T20 WC/T20I) | matches/deliveries | known at start of chase | chase |
| runs_remaining | chase state | target - runs_scored | derived | known at the state | chase |
| wickets_lost / wickets_remaining | chase state | Cumulative dismissals; 10 - lost | deliveries | known at the state | chase |
| balls_elapsed / balls_remaining | chase state | Legal balls bowled; limit (120 or 300) - elapsed. ODI World Cup uses over-end states only | deliveries | known at the state | chase |
| crr | chase state | runs_scored / overs elapsed | derived | known at the state | chase |
| rrr | chase state | runs_remaining / overs remaining | derived | known at the state | chase |
| rr_diff | chase state | crr - rrr | derived | known at the state | chase |
| score_progress | chase state | runs_scored / target | derived | known at the state | chase |
| wicket_pressure | chase state | wickets_lost / (innings_progress + 0.05) | derived | known at the state | chase |
| last18 | chase state | Runs in the last 18 deliveries (momentum) | deliveries | known at the state | chase |
| chase_success | label | 1 if the chasing team won (recorded winner; ODI derived from innings totals) | matches | known only after the match | LABEL ONLY - never a feature |
| runs, wickets (checkpoint) | first-innings state | Runs and wickets after N overs of innings 1 | deliveries | known at checkpoint | first-innings total tasks |
| run_rate, boundary_share, dot_share, runs_last3 | first-innings state | Rates up to the checkpoint | deliveries | known at checkpoint | first-innings total tasks |
| team_prior_mean, venue_prior_mean | first-innings state | Expanding mean of earlier first-innings totals for the team / venue (shifted by one match) | innings table | known before the match | first-innings total tasks |
| final_total | label | Innings-1 final total | innings table | known after the innings | LABEL ONLY |
| prior_avg_5 / prior_avg_10 | batter innings | Mean runs in the previous 5/10 innings (shifted) | batter_innings | known before the innings | batter tasks |
| prior_sr, prior_boundary_rate, prior_innings | batter innings | Career strike rate / boundary rate / innings count before this innings | batter_innings | known before the innings | batter tasks |
| position_bucket | batter innings | Arrival over bucket (opener, top, middle, late) | deliveries | known when the batter arrives | batter tasks (state-dependent) |
| over, balls_before, wickets_before, runs_before, crr_before | delivery | Innings state before the delivery | deliveries | known before the ball | next-ball tasks |
| runs_last12, wkts_last12 | delivery | Runs/wickets in the previous 12 deliveries | deliveries | known before the ball | next-ball tasks |
| batter_balls_before, batter_runs_before, bowler_balls_before | delivery | Batter/bowler workload in the innings so far | deliveries | known before the ball | next-ball tasks |
| bf_win_rate, ch_win_rate, h2h_bf_rate, venue_bf_win_rate | match | Prior win rates over the previous matches (strictly earlier) | matches | known before the match | match outcome task |
| toss_winner_bats_first, toss_decision_bat | match | Toss outcome | matches | known before the first ball | match outcome task |
| first_innings_total_sum, first_innings_lead_abs, toss_bat, year | Test match | Both first-innings totals, their gap, toss decision, year | test matches | known after two innings | Test draw task (state after both first innings) |
| Target Score (T20I raw column) | raw | Populated on innings-1 rows in the source | t20i | FUTURE INFORMATION in innings 1 | excluded everywhere |
| batting_team_won, winner (raw per-delivery columns) | raw | Outcome repeated on every delivery | ipl, t20_wc, odi_wc | future information | excluded everywhere |
| projected_score, pressure_index (ODI WC raw) | raw | Undocumented definitions | odi_wc | unverified | excluded everywhere |

Discretisation rules for itemset mining: `data/transactions/bin_rules.json`.