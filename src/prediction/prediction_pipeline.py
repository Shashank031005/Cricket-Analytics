import json
from datetime import date

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import get_settings
from src.feature_engineering import task_features as T
from src.mining.common.splits import chrono_group_split
from src.utils.metrics import classification_report

S = get_settings()
SEED = S.random_seed
OUT = S.models_dir / "prediction"
REG = {"linear_regression": lambda: make_pipeline(StandardScaler(), LinearRegression()),
       "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
       "random_forest": lambda: RandomForestRegressor(150, max_depth=8, min_samples_leaf=10, n_jobs=1, random_state=SEED),
       "gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=SEED)}
CLF = {"logistic_regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
       "random_forest": lambda: RandomForestClassifier(150, max_depth=8, min_samples_leaf=10, n_jobs=1, random_state=SEED),
       "gradient_boosting": lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=SEED)}
PLAN = {"ipl": (6, 10, 15), "t20i": (6, 10, 15), "t20_wc": (10,), "odi": (10, 20, 30, 40), "odi_wc": (20, 30)}
FIELDS = {
    "first_innings_total": {"inputs": [("runs", "Runs after checkpoint", 0, 400), ("wickets", "Wickets lost", 0, 10)],
                            "optional": [("boundary_share", "Boundary share of balls (0-1)", 0, 1), ("dot_share", "Dot-ball share (0-1)", 0, 1),
                                         ("runs_last3", "Runs in last 3 overs", 0, 120), ("team_prior_mean", "Team's prior mean first-innings total", 0, 500),
                                         ("venue_prior_mean", "Venue prior mean first-innings total", 0, 500)]},
    "test_draw": {"inputs": [("year", "Year", 1877, 2030), ("team1_inn1", "Team 1 first innings runs", 0, 1000), ("team2_inn1", "Team 2 first innings runs", 0, 1000),
                             ("toss_bat", "Toss winner batted first (1/0)", 0, 1)], "optional": []},
    "batter_30plus": {"inputs": [("prior_innings", "Prior innings", 5, 400), ("prior_avg_5", "Mean runs last 5 innings", 0, 150), ("prior_avg_10", "Mean runs last 10 innings", 0, 150),
                                 ("prior_sr", "Career strike rate before", 0, 300)],
                      "optional": [("prior_boundary_rate", "Boundary rate (0-1)", 0, 1), ("position_bucket", "Position bucket 0 opener..3 late", 0, 3), ("chasing", "Chasing (1/0)", 0, 1)]},
}


def _importance(m, feats):
    inner = m[-1] if hasattr(m, "steps") else m
    if hasattr(inner, "coef_"):
        coef = np.ravel(inner.coef_)
        return {k: round(float(v), 4) for k, v in zip(feats, coef)}
    if hasattr(inner, "feature_importances_"):
        return {k: round(float(v), 4) for k, v in zip(feats, inner.feature_importances_)}
    return None


def _split(df, date_col):
    tr, va, te = chrono_group_split(df, date_col, "uid")
    return tr | va, te


def _save(task, ds, name, model, imp, meta):
    OUT.mkdir(parents=True, exist_ok=True)
    key = f"{task}__{ds}__{name}"
    joblib.dump({"model": model, "imputer": imp, "meta": meta}, OUT / f"{key}.joblib")
    return key


def train_regression_task():
    entries = []
    for ds, overs in PLAN.items():
        for n in overs:
            g = T.first_innings_states(ds, n)
            tr, te = _split(g, "date")
            X = g[T.FIRST_INN_FEATURES].to_numpy(float)
            y = g.final_total.to_numpy(float)
            imp = SimpleImputer(strategy="median").fit(X[tr])
            Xi = imp.transform(X)
            for name, build in REG.items():
                m = build().fit(Xi[tr], y[tr])
                pred = m.predict(Xi[te])
                meta = {"task": "first_innings_total", "dataset": ds, "checkpoint_over": n, "model": name, "features": T.FIRST_INN_FEATURES,
                        "medians": dict(zip(T.FIRST_INN_FEATURES, np.round(imp.statistics_, 4).tolist())), "kind": "regression",
                        "metrics": {"mae": round(float(mean_absolute_error(y[te], pred)), 3), "r2": round(float(r2_score(y[te], pred)), 4),
                                    "rmse": round(float(np.sqrt(np.mean((y[te] - pred) ** 2))), 3), "baseline_mae_train_mean": round(float(np.mean(np.abs(y[te] - y[tr].mean()))), 3)},
                        "train_rows": int(tr.sum()), "test_rows": int(te.sum()), "seed": SEED, "created": str(date.today()),
                        "importance": _importance(m, T.FIRST_INN_FEATURES),
                        "limitations": ["Training data are men's matches in this project's cleaned datasets.", "Pitch, weather and player quality are not inputs.",
                                        "Optional fields default to training medians when omitted."]}
                entries.append({"key": _save("first_innings_total", f"{ds}_over{n}", name, m, imp, meta), **{k: meta[k] for k in ("task", "dataset", "checkpoint_over", "model", "metrics")}})
    return entries


def _train_clf(task, ds, df, features, label, name_set=CLF):
    tr, te = _split(df, "date")
    X, y = df[features].to_numpy(float), df[label].to_numpy(int)
    imp = SimpleImputer(strategy="median").fit(X[tr])
    Xi = imp.transform(X)
    out = []
    for name, build in name_set.items():
        m = build().fit(Xi[tr], y[tr])
        p = m.predict_proba(Xi[te])[:, 1]
        rep = classification_report(y[te], p)
        meta = {"task": task, "dataset": ds, "model": name, "features": features, "kind": "classification",
                "medians": dict(zip(features, np.round(imp.statistics_, 4).tolist())),
                "metrics": {"roc_auc": rep["roc_auc"], "pr_auc": rep["pr_auc"], "brier": rep["brier"], "log_loss": rep["log_loss"],
                            "accuracy": rep["at_0.5"]["accuracy"], "f1": rep["at_0.5"]["f1"], "base_rate_test": round(float(y[te].mean()), 4)},
                "calibration": rep["calibration"], "train_rows": int(tr.sum()), "test_rows": int(te.sum()), "seed": SEED, "created": str(date.today()),
                "importance": _importance(m, features),
                "limitations": ["Weak predictive signal is expected for pre-match style tasks; see experiments for baselines.",
                                "Probabilities are uncalibrated estimates; check the calibration table."]}
        out.append({"key": _save(task, ds, name, m, imp, meta), **{k: meta[k] for k in ("task", "dataset", "model", "metrics")}})
    return out


def train_classification_tasks():
    entries = []
    d, f = T.test_draw()
    entries += _train_clf("test_draw", "test", d, f, "label")
    for ds in ("ipl", "t20i"):
        b, f = T.batter_form(ds)
        entries += _train_clf("batter_30plus", ds, b, f, "label30")
    return entries


def build_registry():
    entries = train_regression_task() + train_classification_tasks()
    (OUT / "registry.json").write_text(json.dumps({"fields": FIELDS, "models": entries}), encoding="utf-8")
    return len(entries)
