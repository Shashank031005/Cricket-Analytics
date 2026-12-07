from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.mining.common.splits import chrono_group_split
from src.utils.metrics import regression_report

SEED = 42


class Constant:
    def fit(self, X, y):
        self.m = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


class Heuristic:
    def __init__(self, fn):
        self.fn = fn

    def fit(self, X, y):
        return self

    def predict(self, X):
        return self.fn(X)


def factories(heuristic=None):
    out = {"baseline_train_mean": Constant}
    if heuristic is not None:
        out["baseline_heuristic"] = lambda: Heuristic(heuristic)
    out |= {
        "linear_regression": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "lasso": lambda: make_pipeline(StandardScaler(), Lasso(alpha=0.1, max_iter=5000)),
        "decision_tree": lambda: DecisionTreeRegressor(max_depth=6, min_samples_leaf=20, random_state=SEED),
        "random_forest": lambda: RandomForestRegressor(150, max_depth=8, min_samples_leaf=10, n_jobs=1, random_state=SEED),
        "gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=SEED),
    }
    return out


def run_task(name, df, features, target, date_col, group_col, heuristic=None, bins=None):
    tr, va, te = chrono_group_split(df, date_col, group_col, (0.64, 0.16, 0.20))
    tr = tr | va
    Xall = df[features].to_numpy(float)
    y = df[target].to_numpy(float)
    imp = SimpleImputer(strategy="median").fit(Xall[tr])
    X = imp.transform(Xall)
    Xte, yte = X[te], y[te]
    results = {}
    for mname, build in factories(heuristic).items():
        t = perf_counter()
        model = build().fit(X[tr], y[tr])
        pred = model.predict(Xte)
        rep = regression_report(yte, pred)
        rep["seconds"] = round(perf_counter() - t, 2)
        res = yte - pred
        edges = np.quantile(yte, [0, 0.25, 0.5, 0.75, 1.0])
        ids = np.clip(np.searchsorted(edges, yte, side="right") - 1, 0, 3)
        rep["mae_by_score_quartile"] = [round(float(np.abs(res[ids == b]).mean()), 2) for b in range(4)]
        rep["residual_hist"] = np.histogram(res, bins=20)[0].tolist()
        rep["residual_edges"] = np.round(np.histogram(res, bins=20)[1], 2).tolist()
        sel = np.random.default_rng(SEED).choice(len(yte), min(300, len(yte)), replace=False)
        rep["actual_vs_predicted"] = [[round(float(yte[i]), 1), round(float(pred[i]), 1)] for i in sel]
        inner = model[-1] if hasattr(model, "steps") else model
        if hasattr(inner, "feature_importances_"):
            rep["importance"] = dict(zip(features, np.round(inner.feature_importances_, 4).tolist()))
        if hasattr(inner, "coef_"):
            rep["importance"] = dict(zip(features, np.round(inner.coef_, 4).tolist()))
        results[mname] = rep
    return {"task": name, "features": features, "rows": int(len(df)),
            "split": {"train": int(tr.sum()), "test": int(len(yte))}, "models": results,
            "target_summary_test": {"mean": round(float(yte.mean()), 2), "std": round(float(yte.std()), 2)}}
