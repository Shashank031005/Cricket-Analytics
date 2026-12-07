from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.mining.classification.decision_tree import DecisionTree
from src.mining.classification.naive_bayes import NaiveBayes
from src.mining.common.splits import chrono_group_split, subsample
from src.utils.metrics import best_f1_threshold, classification_report

SEED = 42
UNAVAILABLE = {"xgboost": "package not installed in build environment", "lightgbm": "package not installed in build environment"}


class Prior:
    def fit(self, X, y):
        self.p = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


class Scaled:
    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.s = StandardScaler().fit(X)
        self.model.fit(self.s.transform(X), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self.s.transform(X))


def factories(cap):
    return {
        "baseline_prior": (lambda: Prior(), None),
        "decision_tree_gini": (lambda: DecisionTree("gini", 6, 30), cap["tree"]),
        "decision_tree_info_gain": (lambda: DecisionTree("info_gain", 6, 30), cap["tree"]),
        "decision_tree_gain_ratio": (lambda: DecisionTree("gain_ratio", 6, 30), cap["tree"]),
        "naive_bayes_laplace": (lambda: NaiveBayes(1.0), None),
        "naive_bayes_no_smoothing": (lambda: NaiveBayes(0.0), None),
        "logistic_regression": (lambda: Scaled(LogisticRegression(max_iter=500)), None),
        "svm_rbf": (lambda: Scaled(SVC(C=1.0, probability=True, random_state=SEED)), cap["svm"]),
        "knn": (lambda: Scaled(KNeighborsClassifier(25)), cap["knn"]),
        "random_forest": (lambda: RandomForestClassifier(100, max_depth=10, min_samples_leaf=20, n_jobs=1, random_state=SEED), cap["rf"]),
        "gradient_boosting": (lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=SEED), None),
    }


def run_task(name, df, features, label, date_col, group_col, cap=None, test_cap=60000):
    cap = {"tree": 100000, "svm": 4000, "knn": 20000, "rf": 80000, **(cap or {})}
    tr, va, te = chrono_group_split(df, date_col, group_col)
    Xall = df[features].to_numpy(float)
    y = df[label].to_numpy(int)
    imp = SimpleImputer(strategy="median").fit(Xall[tr])
    X = imp.transform(Xall)
    Xte, yte = X[te], y[te]
    if len(yte) > test_cap:
        idx = np.random.default_rng(SEED).choice(len(yte), test_cap, replace=False)
        Xte, yte = Xte[idx], yte[idx]
    results = {}
    for mname, (build, limit) in factories(cap).items():
        Xtr, ytr = X[tr], y[tr]
        if limit:
            Xtr, ytr = subsample(Xtr, ytr, limit, SEED)
        t = perf_counter()
        try:
            model = build().fit(Xtr, ytr)
            thr = best_f1_threshold(y[va], model.predict_proba(X[va])[:, 1])
            p = model.predict_proba(Xte)[:, 1]
            rep = classification_report(yte, p, thr)
            rep["fit_predict_seconds"] = round(perf_counter() - t, 2)
            rep["train_rows_used"] = int(len(ytr))
            if hasattr(model, "feature_importances_"):
                rep["importance"] = dict(zip(features, np.round(model.feature_importances_, 4).tolist()))
            if isinstance(model, Scaled) and hasattr(model.model, "coef_"):
                rep["importance"] = dict(zip(features, np.round(model.model.coef_[0], 4).tolist()))
            if mname == "decision_tree_gini":
                rep["tree_text"] = model.describe(features, 3)
            results[mname] = rep
        except Exception as exc:
            results[mname] = {"error": f"{type(exc).__name__}: {exc}"}
    majority = max(yte.mean(), 1 - yte.mean())
    return {"task": name, "features": features, "rows": int(len(df)),
            "split": {"train": int(tr.sum()), "validation": int(va.sum()), "test": int(len(yte))},
            "class_balance_test": {"positive_rate": round(float(yte.mean()), 4), "majority_accuracy": round(float(majority), 4)},
            "unavailable_models": UNAVAILABLE, "models": results}
