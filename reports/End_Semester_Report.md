# Multi-Format Cricket Analytics and Data Mining
## End-Semester Project Report

**Team Members**
1. Praveen Kumar TMR – CS23i1024
2. Raghul Vishwa S – CS23I1025
3. Shashank Raman V – CS23I1035
4. Harikrishnan KV – CS23B1056

---

## 1. Executive Summary & Objectives
This End-Semester Report extends the Mid-Semester foundation into a complete, production-structured **Multi-Format Cricket Analytics, Data Mining, and Chase Success Prediction** platform. In addition to ingestion, quality auditing, EDA, and classification, the completed system delivers:
1. **Unified PySpark 3.5.3 Pipeline**: Spark MLlib FP-Growth frequent itemset mining and match-UID grouped Spark ML classification (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `Gaussian NaiveBayes`).
2. **Comprehensive Data Mining Suite**: Regression (15 tasks), Clustering (12 algorithms across 9 entity views), Frequent Itemset Mining (9 custom Python algorithms verified 100% identical to Apriori across 108 runs), Evolutionary Optimization (GA, Differential Evolution, Schema Theorem), and Learning Classifier Systems (Bucket Brigade & XCS).
3. **Dedicated Chase Success Module**: Leakage-safe 2nd-innings chase state modeling, statistical analysis, historical similarity, and live win-probability prediction across **IPL, T20I, T20 World Cup, ODI, and ODI World Cup**.
4. **Interactive Web Application**: FastAPI backend (`backend/`) + React 18 / Plotly frontend (`frontend/`) featuring an **Interactive 10-Category Visualization Studio**, **Algorithm Lab** (with algorithm selector dropdowns and live execution), **Comparison Studio**, and **Prediction Studio** (61 registered models).

---

## 2. System Architecture & PySpark Integration

```text
datasets/ (raw CSVs: 32 files, read-only)
  └─▶ scripts/run_pipeline.py (10-step dependency-ordered workflow)
        ├─ [1–4] Ingestion, Cleaning, Entity Resolution, Analytics Tables, EDA
        ├─ [5–6] Chase State Generation & Transaction Binning
        ├─ [7]   PySpark 3.5.3 Mining (scripts/run_spark_mining.py: FP-Growth + Spark ML)
        └─ [8–10] Classification, Regression, Clustering (+ --extended & --python-fim)
              └─▶ backend/ (FastAPI, thin service layer, POST /api/pipeline/run)
                    └─▶ frontend/ (React 18 + Vite + Plotly.js)
```

* **PySpark Integration (`scripts/run_spark_mining.py`)**: Executes on Spark `3.5.3` (`local[*]`, Java 17). Splits chase states by `xxhash64(uid) % 10` (80% train / 20% test) so no match spans train and test.
* **API Separation**: FastAPI never triggers heavy computation on startup or GET requests; pipeline runs are explicitly started via `POST /api/pipeline/run` and monitored via `GET /api/pipeline/status`.

---

## 3. Data Sources, Quality & Pre-Midsem Summary
*(See Mid-Semester Report Sections 2–5 for full ingestion, entity resolution, and classification details.)*
* **Total Data**: `8,507` matches across 6 formats and `2,156,040` ball-by-ball deliveries across the 5 limited-overs/franchise formats.
* **Data Quality**: `109` automated checks (`87` pass, `22` warn, `0` fail). `365` women's ODI matches excluded cleanly; `61` prediction models registered in `models/prediction/registry.json`.

---

## 4. PySpark Mining Performance & Results

### 4.1 Spark MLlib FP-Growth (`11.73s` total across 10 transaction sets)
| Transaction Set | Transactions | Frequent Itemsets | Association Rules |
| :--- | ---: | ---: | ---: |
| `A_innings_ipl` | 2,436 | 3,447 | 8,851 |
| `A_innings_t20i` | 3,684 | 3,259 | 8,436 |
| `A_innings_odi` | 4,498 | 2,299 | 5,796 |
| `B_batter_ipl` | 10,279 | 1,581 | 3,127 |
| `B_batter_t20i` | 15,076 | 1,535 | 3,086 |
| `C_chase_ipl` | 22,120 | 1,543 | 3,470 |
| `C_chase_t20i` | 31,913 | 1,541 | 3,307 |
| `C_chase_odi` | 91,554 | 1,129 | 2,481 |
| `D_bowling_ipl` | 27,557 | 1,655 | 3,205 |
| `D_bowling_t20i` | 39,358 | 1,577 | 3,169 |

### 4.2 Spark MLlib Chase Classification (`81.12s` total, Match-UID 80/20 Split)
| Format | Train / Test Matches | Logistic Regression (Acc / AUC) | Decision Tree (Acc / AUC) | Random Forest (Acc / AUC) | Gaussian Naive Bayes (Acc / AUC) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **IPL** | 931 / 253 | **0.806 / 0.895** | 0.797 / 0.746 | 0.797 / 0.893 | 0.696 / 0.680 |
| **T20I** | 1,475 / 358 | 0.801 / 0.877 | 0.798 / 0.783 | **0.805 / 0.888** | 0.709 / 0.691 |
| **T20 WC** | 234 / 55 | **0.793 / 0.896** | 0.778 / 0.822 | 0.788 / 0.882 | 0.735 / 0.644 |
| **ODI** | 1,781 / 452 | 0.774 / 0.848 | 0.761 / 0.737 | **0.776 / 0.857** | 0.700 / 0.640 |
| **ODI WC** | 179 / 40 | **0.793 / 0.872** | 0.768 / 0.707 | 0.742 / 0.843 | 0.721 / 0.636 |

---

## 5. Post-Midsem Data Mining Tasks

### 5.1 Regression (15 Tasks, MAE vs Heuristic Baseline)
* **Innings Total Prediction**: Error decreases monotonically as more overs are observed:
  * `IPL`: `25.95` MAE at over 6 (vs `31.33` baseline) → `20.83` at over 10 → **`11.90` MAE** at over 15 (`linear_regression`).
  * `T20I`: `22.78` MAE at over 6 → `17.75` at over 10 → **`12.37` MAE** at over 15 (`ridge`/`lasso`).
  * `ODI`: `45.11` MAE at over 10 → `36.87` at over 20 → `27.15` at over 30 (`random_forest`) → **`16.79` MAE** at over 40 (`linear_regression`).
* **Individual Batter Runs**: `16.53` MAE in IPL (vs `17.33` baseline) and `13.77` MAE in T20I (vs `14.08` baseline) using `random_forest`.

### 5.2 Clustering (12 Algorithms Across 9 Entity Views)
* Evaluated K-Means, K-Medoids, Hierarchical (Ward, Single, Complete, Average, Centroid), Divisive Bisecting K-Means, DBSCAN, Grid-based, and GMM-EM.
* Selected `k` via silhouette maximization (`k=3..5`). Bootstrap stability (ARI) for K-Means reached **`0.978`** on `chase_states_ipl` (silhouette `0.270`), **`0.953`** on `innings_ipl` (`0.250`), **`0.955`** on `bowlers_odi` (`0.232`), and **`0.907`** on `batters_t20i` (`0.241`).

### 5.3 Custom Python Frequent Itemset Mining Benchmark
* All **9 algorithms** (`apriori`, `fp_growth`, `hash_apriori`, `partition_apriori`, `eclat`, `dic`, `aclose`, `pincer_search`, `declat`) produced **100% identical frequent itemsets** to Apriori across all **108 benchmark runs** (`correct_vs_apriori = True`).
* On the largest scalability test (`91,554` ODI chase transactions, support `0.05`, `711` itemsets): `fp_growth` (`0.113s`), `eclat` (`0.129s`), `declat` (`0.134s`), and `aclose` (`0.134s`) were ~10× faster than `apriori` (`1.247s`) and `partition_apriori` (`2.763s`).

### 5.4 Evolutionary Optimization & Learning Classifier Systems
* **Best Playing XI (48-player pool)**: Differential Evolution achieved `11.224` mean fitness and GA achieved `10.872 ± 0.156` (max `11.104`), outperforming Random Search (`10.575`) and Greedy Top-11 (`9.354`). Schema Theorem lower bounds matched empirical selection/survival trajectories across 100 runs.
* **Learning Classifier Systems (8-bit chase state, 4 actions)**: On `237` held-out IPL chases, **XCS** achieved **`0.9442 ± 0.0052`** of optimal empirical reward (vs Bucket Brigade `0.7997 ± 0.0263` and random action `0.9176`).

---

## 6. Chase Success Analysis (5 Formats)
All models are trained and evaluated on chronological, match-grouped splits of over-end chase states (excluding reduced-over and quarantined matches):

| Format | Valid Chases | Win Rate | Test Chases | Production Model | ROC-AUC | Brier | Log Loss | ECE | Baseline ROC-AUC |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **IPL** | 1,184 | 54.48% | 237 | `logistic_regression` | **0.9051** | 0.1346 | 0.4083 | 0.0770 | 0.5000 |
| **T20I** | 1,833 | 50.46% | 367 | `logistic_regression` | **0.9259** | 0.1115 | 0.3471 | 0.0305 | 0.5000 |
| **T20 WC** | 289 | 50.17% | 58 | `logistic_regression` | **0.9524** | 0.0888 | 0.2779 | 0.0485 | 0.5000 |
| **ODI** | 2,233 | 47.51% | 447 | `logistic_regression` | **0.8782** | 0.1422 | 0.4335 | 0.0236 | 0.5000 |
| **ODI WC** | 219 | 42.01% | 44 | `logistic_regression` | **0.9639** | 0.1103 | 0.3346 | 0.1285 | 0.5000 |

**Key Findings**:
* `logistic_regression` was selected as the production model across all 5 formats due to consistently lowest Brier score and Log Loss alongside strong ROC-AUC (`0.88–0.96`).
* In IPL checkpoint analysis, `logistic_regression` ROC-AUC rises smoothly from `0.825` (over 1) and `0.837` (over 3) to `0.909` (over 10) and `0.947` (over 15).

---

## 7. Visualization System & UI
The React + Plotly frontend includes:
* **Interactive Visualization Studio** (`frontend/src/pages/Visualization.jsx`): Supports all **10 required chart categories** (*Pie, Histogram, Line chart, Heatmap, Grouped bar, Violin, Stacked area, Pareto, Horizontal bar, Box plot*) with format, season, and innings filters, interactive tooltips, legends, and PNG export.
* **Algorithm Lab** (`frontend/src/pages/AlgorithmLab.jsx`): Dedicated tabs for **PySpark Mining**, **Frequent Itemsets**, **Classification**, **Regression**, **Clustering**, **Genetic Algorithm**, **Schema Analysis**, and **Learning Classifier Systems**, with algorithm selector dropdowns and live execution panels.
* **Chase Success Module** (`frontend/src/pages/ChaseSuccess.jsx`): Dedicated tabs for Overview, Statistical Analysis, Situation Analysis, Model Comparison (with scope & algorithm selectors), Live Win-Probability Prediction, Feature Impact, and Historical Examples.

---

## 8. Reproducibility & Verification
1. Set up Python 3.11 + Java 17 (`JAVA_HOME=/opt/homebrew/opt/openjdk@17`) and install `requirements.txt`.
2. Run the full pipeline: `python scripts/run_pipeline.py` (add `--extended --python-fim` for all research modules).
3. Run the test suite: `python -m unittest discover -s tests -t . -v`.
4. Launch backend (`uvicorn backend.main:app --port 8000`) and frontend (`cd frontend && npm install && npm run dev`).
