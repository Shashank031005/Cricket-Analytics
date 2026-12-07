import numpy as np
from sklearn import metrics as M


def curve_points(x, y, n=60):
    idx = np.unique(np.linspace(0, len(x) - 1, min(n, len(x))).astype(int))
    return [[round(float(x[i]), 4), round(float(y[i]), 4)] for i in idx]


def calibration(y, p, bins=10):
    q = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:
        return []
    ids = np.clip(np.searchsorted(q, p, side="right") - 1, 0, len(q) - 2)
    return [{"mean_pred": round(float(p[ids == b].mean()), 4), "observed": round(float(y[ids == b].mean()), 4),
             "n": int((ids == b).sum())} for b in range(len(q) - 1) if (ids == b).any()]


def best_f1_threshold(y, p):
    prec, rec, thr = M.precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))]) if len(thr) else 0.5


def at_threshold(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = M.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": round(float(thr), 4), "accuracy": round(float(M.accuracy_score(y, pred)), 4),
            "precision": round(float(M.precision_score(y, pred, zero_division=0)), 4),
            "recall": round(float(M.recall_score(y, pred, zero_division=0)), 4),
            "f1": round(float(M.f1_score(y, pred, zero_division=0)), 4),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def classification_report(y, p, tuned_thr=None):
    y, p = np.asarray(y), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    out = {"at_0.5": at_threshold(y, p, 0.5), "brier": round(float(M.brier_score_loss(y, p)), 5),
           "log_loss": round(float(M.log_loss(y, p)), 5)}
    if len(np.unique(y)) == 2:
        out["roc_auc"] = round(float(M.roc_auc_score(y, p)), 4)
        out["pr_auc"] = round(float(M.average_precision_score(y, p)), 4)
        fpr, tpr, _ = M.roc_curve(y, p)
        pr, rc, _ = M.precision_recall_curve(y, p)
        out["roc_curve"], out["pr_curve"] = curve_points(fpr, tpr), curve_points(rc, pr)
    if tuned_thr is not None:
        out["tuned"] = at_threshold(y, p, tuned_thr)
    out["calibration"] = calibration(y, p)
    return out


def regression_report(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    mse = float(M.mean_squared_error(y, pred))
    return {"mae": round(float(M.mean_absolute_error(y, pred)), 3), "mse": round(mse, 3),
            "rmse": round(mse ** 0.5, 3), "r2": round(float(M.r2_score(y, pred)), 4)}
