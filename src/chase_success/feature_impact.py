import json

from config.settings import get_settings
from src.chase_success import predictor as P
from src.chase_success import snapshot_builder as SB

S = get_settings()


def build(ds):
    bundle = P.load(ds)
    meta = bundle["meta"]
    comp = json.loads((S.experiments_dir / "chase_success" / f"{ds}_comparison.json").read_text())
    coefs, tree, rf = {}, {}, {}
    for scope, r in comp.items():
        m = r["models"]
        if "importance" in m.get("logistic_regression", {}):
            coefs[scope] = m["logistic_regression"]["importance"]
        if "importance" in m.get("decision_tree_gini", {}):
            tree[scope] = m["decision_tree_gini"]["importance"]
        if "importance" in m.get("random_forest", {}):
            rf[scope] = m["random_forest"]["importance"]
    fmt = "T20" if ds in ("ipl", "t20i", "t20_wc") else "ODI"
    sens = {}
    if fmt == "T20":
        grid = [("target 160, 10 overs, 2 wickets down", 160, 60, 2), ("target 180, 10 overs, 5 wickets down", 180, 60, 5), ("target 200, 15 overs, 4 wickets down", 200, 90, 4)]
    else:
        grid = [("target 280, 25 overs, 2 wickets down", 280, 150, 2), ("target 300, 35 overs, 5 wickets down", 300, 210, 5), ("target 250, 15 overs, 1 wicket down", 250, 90, 1)]
    for label, target, balls, wk in grid:
        sens[label] = P.sensitivity(ds, target, balls, wk)
    return {"format": SB.FORMAT_LABEL[ds], "production_model": meta["model"], "permutation_importance_auc_drop": meta["permutation_importance_auc_drop"],
            "logistic_regression_standardised_coefficients_by_scope": coefs, "decision_tree_importance_by_scope": tree,
            "random_forest_importance_by_scope": rf, "sensitivity_probability_vs_runs_scored": sens,
            "notes": ["SHAP is not installed in the build environment; permutation importance (drop in ROC-AUC) is used instead.",
                      "Features are strongly correlated, so single-feature importances overlap."]}


def build_all():
    out = S.outputs_dir / "statistics" / "chase"
    for ds in SB.FORMAT_LABEL:
        (out / f"impact_{ds}.json").write_text(json.dumps(build(ds)), encoding="utf-8")
