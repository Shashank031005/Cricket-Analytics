import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.chase_success import training_pipeline as TP

CLS = ("accuracy", "precision", "recall", "f1")


def main(datasets):
    for ds in datasets:
        res = TP.compare(ds)
        for scope, r in res.items():
            rows = [{"model": m, "acc": v["at_0.5"]["accuracy"], "f1": v["at_0.5"]["f1"], "auc": v["roc_auc"], "pr": v["pr_auc"],
                     "brier": v["brier"], "ll": v["log_loss"]} for m, v in r["models"].items() if "error" not in v]
            df = pd.DataFrame(rows).set_index("model")
            print(f"\n== {ds} {scope} test={r['split']['test']} base={r['class_balance_test']['positive_rate']}")
            print(df.loc[["baseline_prior", "decision_tree_gini", "naive_bayes_laplace", "logistic_regression", "random_forest", "gradient_boosting"]].round(3).to_string() if scope == "over_end_all" else df.loc[["baseline_prior", "logistic_regression", "gradient_boosting"]].round(3).to_string())
        meta = TP.train_production(ds)
        print(ds, "PRODUCTION", meta["model"], meta["test_metrics"]["roc_auc"], meta["test_metrics"]["brier"], meta["test_metrics"]["ece"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
