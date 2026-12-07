import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from config.settings import get_settings
from src.feature_engineering import task_features as T
from src.mining.regression.pipeline import run_task

OUT = get_settings().experiments_dir / "regression"
TOTAL_OVERS = {"ipl": 20, "t20i": 20, "t20_wc": 20, "odi": 50, "odi_wc": 50}
PLAN = {"ipl": (6, 10, 15), "t20i": (6, 10, 15), "t20_wc": (10,), "odi": (10, 20, 30, 40), "odi_wc": (20, 30)}


def save(res):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{res['task']}.json").write_text(json.dumps(res), encoding="utf-8")
    rows = [{"model": m, **{k: r[k] for k in ("mae", "rmse", "r2")}} for m, r in res["models"].items()]
    print("\n==", res["task"], res["split"], res["target_summary_test"])
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    for ds, overs in PLAN.items():
        for n in overs:
            g = T.first_innings_states(ds, n)
            total = TOTAL_OVERS[ds]
            heur = (lambda X, n=n, total=total: X[:, 0] / n * total)
            save(run_task(f"first_innings_total_{ds}_over{n}", g, T.FIRST_INN_FEATURES, "final_total", "date", "uid", heur))
    b, feats = T.batter_form("ipl")
    save(run_task("batter_innings_runs_ipl", b, feats, "runs", "date", "uid", lambda X: X[:, 2]))
    b, feats = T.batter_form("t20i")
    save(run_task("batter_innings_runs_t20i", b, feats, "runs", "date", "uid", lambda X: X[:, 2]))


if __name__ == "__main__":
    main()
