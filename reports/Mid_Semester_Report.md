# Multi-Format Cricket Analytics and Data Mining
## Mid-Semester Project Report

**Team Members**
1. Praveen Kumar TMR – CS23i1024
2. Raghul Vishwa S – CS23I1025
3. Shashank Raman V – CS23I1035
4. Harikrishnan KV – CS23B1056

---

## 1. Problem Statement and Objectives
This project builds a reproducible, leakage-safe multi-format cricket analytics and data mining platform covering **Test, IPL, ODI, ODI World Cup, T20I, and T20 World Cup** data. The Mid-Semester phase establishes:
1. **Explicit Registry Ingestion & Integrity Verification**: Load all 32 raw CSV files across 6 cricket formats + venue master with SHA-256 manifest verification.
2. **Preprocessing, Standardization & Entity Resolution**: Normalize team names, resolve venue names across formats, and detect/exclude women's matches from the men's ODI dataset without modifying raw files.
3. **Data Quality Auditing**: Run automated schema, delivery-count, wicket-count, overlap, and chase-label validation checks.
4. **Exploratory & Statistical Analysis**: Generate match, innings, over-progression, phase (powerplay/middle/death), season-trend, batting, and bowling statistics.
5. **Leakage-Safe Classification**: Evaluate multiple classifiers (Logistic Regression, Decision Trees, Naive Bayes, SVM-RBF, KNN, Random Forest, Gradient Boosting) against majority-prior baselines under chronological match-grouped splits.

---

## 2. Data Sources and Preprocessing

### 2.1 Dataset Inventory (after filtering)
| Format | Matches | Ball-by-Ball Deliveries | Granularity | Notes |
| :--- | ---: | ---: | :--- | :--- |
| **IPL** | 1,243 | 295,732 | Ball-by-ball | Men's T20 franchise |
| **T20I** | 1,842 | 425,119 | Ball-by-ball | Men's international T20 |
| **T20 World Cup** | 334 | 76,446 | Ball-by-ball | ICC Men's T20 WC |
| **ODI** | 2,310 | 1,229,346 | Ball-by-ball | 365 women's matches (194,922 rows) excluded |
| **ODI World Cup** | 241 | 129,397 | Ball-by-ball | Over-end chase states only (no legal-ball flag) |
| **Test** | 2,537 | — | Match / Card | Batting, bowling, FoW, partnership cards |

### 2.2 Data Quality & Entity Resolution
* **Automated Quality Checks**: `109` total checks — **`87` pass**, **`22` warn**, **`0` fail**.
* **Women's Match Exclusion**: The raw ODI CSV contained 365 women's matches; detected via a name-based heuristic (`>= 5` women-only player names) and excluded into `data/processed/` while keeping `datasets/` read-only.
* **Cross-Dataset Overlap**: `202 / 241` ODI World Cup matches also appear in the ODI dataset; `221 / 334` T20 World Cup matches also appear in T20I.
* **Venue Mapping**: Validated against `venues_master.csv` (`44` geo-validated, `33` boundary-validated, `44` pitch-validated venues). Placeholder coordinates in the master file are flagged and excluded from spatial claims.
* **Chase Labels**: Validated chase-win labels across formats (`IPL`: 1,218 valid, 54.68% win rate; `ODI`: 2,249 valid, 47.31%; `ODI WC`: 241 valid, 40.25%; `T20 WC`: 324 valid, 50.31%; `T20I`: 1,842 valid, 50.38%).

---

## 3. Statistical & Graphical Analysis
Exploratory statistics are generated per format in `outputs/statistics/<format>/` and served interactively via FastAPI and React + Plotly:
* **Innings & Over Progression**: Mean runs, wickets, and cumulative scoring across overs 1–20 (T20) and 1–50 (ODI).
* **Phase Breakdown**: Powerplay, middle, and death over run rates, boundary percentages, dot-ball percentages, and wickets per over.
* **Season Trends**: Multi-year progression of run rates, sixes per match, boundary share, and dot-ball share.
* **Player & Team Rankings**: Qualified batter strike-rate/average distributions, bowler economy/wicket-type distributions, and match-relative performance metrics.

---

## 4. Classification Methodology & Leakage Policy
* **Chronological Match-Grouped Splits**: Matches are sorted chronologically and split into `train / validation / test` by match `uid` so no deliveries from the same match ever appear in both training and test sets.
* **Baselines**: Every task reports `baseline_prior` alongside trained classifiers.
* **Evaluation Metrics**: Accuracy, Precision, Recall, F1 (at 0.5 and validation-tuned threshold), ROC-AUC, PR-AUC, Brier Score, and Log Loss.

---

## 5. Mid-Semester Classification Results (Test Set ROC-AUC)

| Task | Test Rows | Best Model | Best ROC-AUC | Baseline ROC-AUC |
| :--- | ---: | :--- | ---: | ---: |
| `high_first_innings_total_ipl_over10` | 249 | `logistic_regression` | **0.8742** | 0.5000 |
| `high_first_innings_total_t20i_over10` | 369 | `knn` | **0.9062** | 0.5000 |
| `high_first_innings_total_odi_over30` | 462 | `naive_bayes_laplace` | **0.9085** | 0.5000 |
| `next_ball_wicket_ipl` | 58,968 | `gradient_boosting` | **0.5958** | 0.5000 |
| `batter_30plus_ipl` | 3,341 | `logistic_regression` | **0.7038** | 0.5000 |
| `ipl_match_outcome_batting_first_wins` | 244 | `decision_tree_gain_ratio` | **0.5185** | 0.5000 |
| `test_draw_after_first_innings` | 504 | `naive_bayes_no_smoothing` | **0.7347** | 0.5000 |

**Interpretation**:
* Mid-innings score-state tasks (`over10` in T20, `over30` in ODI) achieve strong discrimination (`0.87–0.91` ROC-AUC) because cumulative runs, wickets lost, and phase directly constrain final totals.
* Fine-grained ball-level wicket prediction (`next_ball_wicket_ipl`, `0.596` ROC-AUC) and pre-toss/match-outcome prediction (`0.519` ROC-AUC) remain near-aleatoric, confirming that no target leakage is inflating performance.

---

## 6. Mid-Semester Limitations
1. ODI chase labels derived from innings totals cannot distinguish Duckworth–Lewis (D/L) revised targets from natural chases; reduced-over matches are filtered from the Chase Success modeling set.
2. `ODI World Cup` lacks a legal-ball column, restricting chase states to over-end checkpoints.
3. Small tournament sample sizes (`T20 WC`: 289 valid chases; `ODI WC`: 219 valid chases) yield wider confidence intervals than `IPL` (1,184) or `ODI` (2,233).
