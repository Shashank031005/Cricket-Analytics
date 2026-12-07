# Limitations

- The ODI file contained 365 women's matches; they are excluded by a name-based heuristic (5+ women-only names). Undetected women's matches cannot be ruled out.
- ODI chase labels are derived from innings totals and cannot capture D/L, no-result or abandoned matches; reduced-over matches cannot be detected for ODI and T20I.
- ODI World Cup CSV holds 241 of the 265 matches in the JSON collection; legal-ball counts are unavailable, so only over-end states are used and the JSON files were not integrated.
- T20 World Cup (289 chases) and ODI World Cup (219 chases) have small test sets (58 and 44 chases); their metrics are noisy. ODI World Cup calibration error is high (0.128).
- Venue master: 201 of 245 venues carry placeholder geography; boundaries and pitch fields are only used where not templated. Venue is not a chase-model input.
- Team and player identity across datasets is name-based except Cricsheet ids; player linking is approximate.
- Pre-match tasks (match outcome) have no usable signal in this data (ROC-AUC about 0.52).
- Cluster structure is weak (silhouette 0.20-0.27): cricketers form a continuum, so archetypes are descriptive.
- The LCS reward is an offline, association-based reward; learned rules are not causal strategy advice. Bucket Brigade underperformed the random baseline in this configuration.
- XGBoost, LightGBM, SHAP and PySpark were not available in the build environment; permutation importance replaces SHAP, hist gradient boosting replaces XGBoost.
