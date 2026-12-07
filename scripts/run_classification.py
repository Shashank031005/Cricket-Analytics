import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from config.settings import get_settings
from src.feature_engineering import task_features as T
from src.mining.classification.pipeline import run_task
from src.utils.logging import get_logger

log = get_logger("classification")
OUT = get_settings().experiments_dir / "classification"


def save(res):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{res['task']}.json").write_text(json.dumps(res), encoding="utf-8")
    rows = [{"model": m, **{k: v for k, v in (r.get("at_0.5", {}) | {"roc_auc": r.get("roc_auc"), "pr_auc": r.get("pr_auc")}).items() if k != "confusion"},
             "f1_tuned": r.get("tuned", {}).get("f1"), "brier": r.get("brier"), "log_loss": r.get("log_loss"),
             "seconds": r.get("fit_predict_seconds")} for m, r in res["models"].items() if "error" not in r]
    print("\n==", res["task"], res["split"], res["class_balance_test"])
    print(pd.DataFrame(rows).drop(columns=["threshold"]).round(3).to_string(index=False))
    errs = {m: r["error"] for m, r in res["models"].items() if "error" in r}
    if errs:
        print("ERRORS", errs)


def main():
    for ds, over in (("ipl", 10), ("t20i", 10), ("odi", 30)):
        g = T.first_innings_states(ds, over)
        g = g.assign(label=(g.final_total >= g.final_total.iloc[: int(len(g) * 0.64)].median()).astype(int))
        save(run_task(f"high_first_innings_total_{ds}_over{over}", g, T.FIRST_INN_FEATURES, "label", "date", "uid"))
    d, feats = T.next_ball_wicket("ipl")
    save(run_task("next_ball_wicket_ipl", d, feats, "label", "match_date", "uid", cap={"tree": 60000}))
    b, feats = T.batter_form("ipl")
    save(run_task("batter_30plus_ipl", b, feats, "label30", "date", "uid"))
    o, feats = T.ipl_match_outcome()
    save(run_task("ipl_match_outcome_batting_first_wins", o, feats, "label", "date", "uid"))
    x, feats = T.test_draw()
    save(run_task("test_draw_after_first_innings", x, feats, "label", "date", "uid"))


if __name__ == "__main__":
    main()
