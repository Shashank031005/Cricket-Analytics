# Algorithms implemented

| Area | Algorithms | Code | Evidence |
| Frequent itemsets | Apriori, FP-Growth, hash Apriori, partition Apriori, Eclat, DIC, AClose, Pincer-Search, dEclat (extra) | `src/mining/frequent_itemsets/` | `tests/test_mining.py`, `experiments/frequent_itemsets/results.json` |
| Classification | Decision tree (Gini, information gain, gain ratio; own), Naive Bayes with Laplace (own), logistic regression, SVM, KNN, random forest, histogram gradient boosting | `src/mining/classification/` | `experiments/classification/` |
| Regression | Linear, ridge, lasso, decision tree, random forest, histogram gradient boosting, baselines | `src/mining/regression/` | `experiments/regression/` |
| Clustering | k-means, k-medoids, agglomerative (5 linkages), divisive (bisecting), DBSCAN, grid-based, EM (own), GMM (sklearn) | `src/mining/clustering/` | `experiments/clustering/` |
| Evolutionary | GA (roulette, single-point crossover, mutation, elitism), schema theorem calculations, differential evolution | `src/mining/evolutionary/` | `experiments/genetic_algorithm/` |
| LCS | Bucket Brigade LCS, XCS | `src/mining/lcs/` | `experiments/lcs/` |
| Chase | State generator, statistics, 11-model comparison per format and snapshot, production model, similarity, predictor | `src/chase_success/` | `experiments/chase_success/`, `models/chase_success/` |

Not available in the build environment: XGBoost, LightGBM, SHAP (replaced by histogram gradient boosting and permutation importance).
