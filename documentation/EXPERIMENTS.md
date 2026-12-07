# Experiment results (generated from saved outputs)

All numbers below are read from `experiments/` and `models/`; seed 42.

## Frequent itemset mining

All 108 algorithm runs match Apriori exactly: True.

IPL chase-state set, support 0.10:

| algorithm | seconds | itemsets | candidates |
|---|---|---|---|
| apriori | 0.255 | 287 | 423 |
| fp_growth | 0.044 | 287 | 0 |
| hash_apriori | 0.29 | 287 | 352 |
| partition_apriori | 0.552 | 287 | 425 |
| eclat | 0.035 | 287 | 672 |
| dic | 0.374 | 287 | 424 |
| aclose | 0.035 | 287 | 297 |
| pincer_search | 0.045 | 287 | 495 |
| declat | 0.035 | 287 | 672 |

## Classification (best ROC-AUC per task on the chronological test set)

| task | best | best_value | baseline | baseline_value | test_rows |
|---|---|---|---|---|---|
| high_first_innings_total_ipl_over10 | logistic_regression | 0.8742 | baseline_prior | 0.5 | 249 |
| high_first_innings_total_t20i_over10 | knn | 0.9062 | baseline_prior | 0.5 | 369 |
| high_first_innings_total_odi_over30 | naive_bayes_laplace | 0.9085 | baseline_prior | 0.5 | 462 |
| next_ball_wicket_ipl | gradient_boosting | 0.5943 | baseline_prior | 0.5 | 58968 |
| batter_30plus_ipl | logistic_regression | 0.7038 | baseline_prior | 0.5 | 3341 |
| ipl_match_outcome_batting_first_wins | decision_tree_gain_ratio | 0.5185 | baseline_prior | 0.5 | 244 |
| test_draw_after_first_innings | naive_bayes_no_smoothing | 0.7347 | baseline_prior | 0.5 | 504 |

## Regression (MAE; baseline is the heuristic or train-mean)

| task | best | best_value | baseline | baseline_value | test_rows |
|---|---|---|---|---|---|
| first_innings_total_ipl_over6 | linear_regression | 25.95 | baseline_heuristic | 31.32 | 249 |
| first_innings_total_ipl_over10 | linear_regression | 20.83 | baseline_heuristic | 23.39 | 249 |
| first_innings_total_ipl_over15 | linear_regression | 11.9 | baseline_heuristic | 14.55 | 249 |
| first_innings_total_t20i_over6 | ridge | 22.78 | baseline_heuristic | 28.48 | 369 |
| first_innings_total_t20i_over10 | ridge | 17.75 | baseline_heuristic | 20.97 | 369 |
| first_innings_total_t20i_over15 | lasso | 12.37 | baseline_heuristic | 13.76 | 369 |
| first_innings_total_t20_wc_over10 | lasso | 20.07 | baseline_heuristic | 21.82 | 67 |
| first_innings_total_odi_over10 | random_forest | 45.11 | baseline_heuristic | 59.91 | 462 |
| first_innings_total_odi_over20 | random_forest | 36.87 | baseline_heuristic | 48.92 | 462 |
| first_innings_total_odi_over30 | random_forest | 27.15 | baseline_heuristic | 39.44 | 462 |
| first_innings_total_odi_over40 | gradient_boosting | 16.72 | baseline_heuristic | 27.47 | 462 |
| first_innings_total_odi_wc_over20 | linear_regression | 51.58 | baseline_heuristic | 46.15 | 48 |
| first_innings_total_odi_wc_over30 | linear_regression | 34.02 | baseline_heuristic | 37.4 | 48 |
| batter_innings_runs_ipl | random_forest | 16.53 | baseline_heuristic | 17.33 | 3341 |
| batter_innings_runs_t20i | random_forest | 13.77 | baseline_heuristic | 14.08 | 4081 |

## Clustering (k-means)

| entity | rows | k | kmeans_silhouette | kmeans_db | kmeans_stability | dbscan_clusters | dbscan_noise |
|---|---|---|---|---|---|---|---|
| batters_ipl | 184 | 3 | 0.2485 | 1.435 | 0.5542 | 1 | 4.35 |
| batters_t20i | 514 | 3 | 0.241 | 1.357 | 0.9066 | 1 | 4.67 |
| batters_odi | 292 | 5 | 0.2221 | 1.282 | 0.8085 | 1 | 5.14 |
| bowlers_ipl | 211 | 3 | 0.24 | 1.411 | 0.7484 | 1 | 4.74 |
| bowlers_t20i | 594 | 4 | 0.2013 | 1.515 | 0.8517 | 1 | 4.71 |
| bowlers_odi | 472 | 3 | 0.2319 | 1.395 | 0.9545 | 1 | 5.08 |
| teams_ipl_seasons | 166 | 3 | 0.1992 | 1.563 | 0.6805 | 1 | 1.81 |
| innings_ipl | 2468 | 3 | 0.2498 | 1.304 | 0.9528 | 4 | 4.39 |
| chase_states_ipl | 6000 | 3 | 0.2696 | 1.246 | 0.9783 | 2 | 4.61 |

## Genetic algorithm

GA 10.8718 +/- 0.156 (30 seeds), DE 11.2253, random search 10.5747, greedy 9.354.

## Learning classifier systems (share of optimal reward on held-out chases)

Bucket Brigade {'mean': 0.7997, 'std': 0.0263}, XCS {'mean': 0.9442, 'std': 0.0052}; baselines {'random_action': 0.917606290988932, 'always_Aggressive': 0.9763331219146872, 'always_Accumulate': 0.8918455782449387, 'always_PreserveWickets': 0.8225471555741127, 'always_HighRisk': 0.7406923435982247, 'train_table_best_action': 0.9763555860385076}

## Chase success (production models, held-out chronological test chases)

| format | chases | success_rate | model | roc_auc | brier | ece | log_loss | test_chases |
|---|---|---|---|---|---|---|---|---|
| ipl | 1184 | 0.5448 | logistic_regression | 0.9051 | 0.1346 | 0.077 | 0.4083 | 237 |
| t20i | 1833 | 0.5046 | logistic_regression | 0.9259 | 0.1115 | 0.0305 | 0.3471 | 367 |
| t20_wc | 289 | 0.5017 | logistic_regression | 0.9524 | 0.0888 | 0.0485 | 0.2779 | 58 |
| odi | 2233 | 0.4751 | logistic_regression | 0.8782 | 0.1422 | 0.0236 | 0.4335 | 447 |
| odi_wc | 219 | 0.4201 | logistic_regression | 0.9639 | 0.1103 | 0.1285 | 0.3346 | 44 |