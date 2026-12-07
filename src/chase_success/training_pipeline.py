import json
from datetime import date

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import get_settings
from src.chase_success import snapshot_builder as SB
from src.mining.classification.pipeline import run_task
from src.mining.common.splits import chrono_group_split
from src.utils.metrics import classification_report

S = get_settings()
SEED = S.random_seed
CAND = {
    "logistic_regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "random_forest": lambda: RandomForestClassifier(150, max_depth=12, min_samples_leaf=40, n_jobs=1, random_state=SEED),
    "gradient_boosting": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_depth=5, random_state=SEED),
}


def compare(ds):
    states = SB.load_states(ds)
    fmt = states.format.iloc[0]
    out = {}
    oe = SB.over_end(states)
    out["over_end_all"] = run_task(f"{ds}_over_end_all", oe, SB.FEATURES, "chase_success", "match_date", "uid")
    for name, balls in SB.checkpoints(fmt).items():
        snap = SB.snapshot(states, balls)
        if len(snap) >= 150 and snap.chase_success.nunique() == 2:
            out[name] = run_task(f"{ds}_{name}", snap, SB.FEATURES, "chase_success", "match_date", "uid")
    path = S.experiments_dir / "chase_success"
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{ds}_comparison.json").write_text(json.dumps(out), encoding="utf-8")
    return out


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    ids = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = ids == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def train_production(ds):
    states = SB.load_states(ds)
    oe = SB.over_end(states)
    tr, va, te = chrono_group_split(oe, "match_date", "uid")
    X, y = oe[SB.FEATURES].to_numpy(float), oe.chase_success.to_numpy(int)
    imp = SimpleImputer(strategy="median").fit(X[tr])
    X = imp.transform(X)
    val = {}
    for name, build in CAND.items():
        m = build().fit(X[tr], y[tr])
        p = np.clip(m.predict_proba(X[va])[:, 1], 1e-6, 1 - 1e-6)
        val[name] = {"log_loss": float(log_loss(y[va], p)), "roc_auc": float(roc_auc_score(y[va], p))}
    chosen = min(val, key=lambda k: val[k]["log_loss"])
    model = CAND[chosen]().fit(X[tr], y[tr])
    p_te = model.predict_proba(X[te])[:, 1]
    test_report = classification_report(y[te], p_te)
    test_report["ece"] = round(ece(y[te], p_te), 4)
    final = CAND[chosen]().fit(X[tr | va], y[tr | va])
    sel = np.random.default_rng(SEED).choice(np.where(te)[0], min(8000, int(te.sum())), replace=False)
    pi = permutation_importance(final, X[sel], y[sel], scoring="roc_auc", n_repeats=4, random_state=SEED, n_jobs=1)
    meta = {"dataset": ds, "format": SB.FORMAT_LABEL[ds], "model": chosen, "selection": "lowest validation log loss", "validation": val,
            "features": SB.FEATURES, "trained_on": "over-end states (state after each completed over), chronological match split 64/16/20, refit on train+validation",
            "train_chases": int(oe[tr | va].uid.nunique()), "test_chases": int(oe[te].uid.nunique()), "test_rows": int(te.sum()),
            "date_range": [str(oe.match_date.min().date()), str(oe.match_date.max().date())], "seed": SEED, "created": str(date.today()),
            "test_metrics": {k: test_report[k] for k in ("roc_auc", "pr_auc", "brier", "log_loss", "ece", "at_0.5")},
            "calibration": test_report["calibration"], "roc_curve": test_report["roc_curve"], "pr_curve": test_report["pr_curve"],
            "permutation_importance_auc_drop": dict(zip(SB.FEATURES, np.round(pi.importances_mean, 4).tolist())),
            "base_rate_test": round(float(y[te].mean()), 4), "feature_medians": dict(zip(SB.FEATURES, np.round(imp.statistics_, 4).tolist())),
            "caveats": ["Probabilities are estimates from historical data, not certainties.",
                        "Teams, venue, pitch and player quality are not model inputs.",
                        "Reduced-over (D/L) chases are excluded where detectable."]}
    S.models_dir.joinpath("chase_success").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "imputer": imp, "meta": meta}, S.models_dir / "chase_success" / f"{ds}.joblib")
    return meta
