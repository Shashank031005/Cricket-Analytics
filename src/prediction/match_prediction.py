import json

import joblib
import numpy as np

from config.settings import get_settings
from src.prediction.prediction_pipeline import FIELDS

S = get_settings()
OUT = S.models_dir / "prediction"
_BUNDLES = {}


class InvalidInput(ValueError):
    pass


def registry():
    path = OUT / "registry.json"
    if not path.is_file():
        raise FileNotFoundError("prediction models are not trained; run scripts/run_prediction_studio.py")
    return json.loads(path.read_text())


def _bundle(key):
    if key not in _BUNDLES:
        _BUNDLES[key] = joblib.load(OUT / f"{key}.joblib")
    return _BUNDLES[key]


def list_models(task=None):
    return [m for m in registry()["models"] if task in (None, m["task"])]


def predict(task, dataset, model, inputs, checkpoint_over=None):
    if task not in FIELDS:
        raise InvalidInput(f"unknown task '{task}'")
    key = f"{task}__{dataset}{'_over' + str(checkpoint_over) if checkpoint_over else ''}__{model}"
    if not (OUT / f"{key}.joblib").is_file():
        raise InvalidInput(f"no trained and validated model for {key}")
    bundle = _bundle(key)
    meta = bundle["meta"]
    spec = {name: (lo, hi) for name, _, lo, hi in FIELDS[task]["inputs"] + FIELDS[task]["optional"]}
    required = [n for n, *_ in FIELDS[task]["inputs"]]
    missing = [n for n in required if inputs.get(n) in (None, "")]
    if missing:
        raise InvalidInput(f"missing required inputs: {missing}")
    row, defaults = {}, []
    for f in meta["features"]:
        raw = inputs.get(f)
        if raw in (None, ""):
            row[f] = meta["medians"][f]
            defaults.append(f)
            continue
        v = float(raw)
        lo, hi = spec.get(f, (-np.inf, np.inf))
        if not lo <= v <= hi:
            raise InvalidInput(f"{f}={v} outside allowed range [{lo}, {hi}]")
        row[f] = v
    if task == "first_innings_total":
        overs = meta["checkpoint_over"]
        row["run_rate"] = row["runs"] / overs
        if "run_rate" in defaults:
            defaults.remove("run_rate")
        if row["runs"] > 36 * overs:
            raise InvalidInput("runs are implausibly high for the number of overs")
    x = bundle["imputer"].transform(np.array([[row[f] for f in meta["features"]]], float))
    out = {"task": task, "dataset": dataset, "model": model, "inputs_used": row, "defaulted_features": defaults, "metrics": meta["metrics"],
           "importance": meta["importance"], "limitations": meta["limitations"], "trained_rows": meta["train_rows"]}
    if meta["kind"] == "regression":
        pred = float(bundle["model"].predict(x)[0])
        mae = meta["metrics"]["mae"]
        out |= {"prediction": round(pred, 1), "unit": "runs", "interval_hint": [round(pred - 1.5 * mae, 1), round(pred + 1.5 * mae, 1)],
                "explanation": f"Typical absolute error on held-out matches is {mae} runs; the range shown is prediction +/- 1.5 x MAE (a rough guide, not a confidence interval)."}
    else:
        p = float(np.clip(bundle["model"].predict_proba(x)[0, 1], 0.001, 0.999))
        out |= {"probability": round(p, 4), "calibration": meta["calibration"],
                "explanation": f"Held-out ROC-AUC is {meta['metrics']['roc_auc']} against a base rate of {meta['metrics']['base_rate_test']}."}
    return out
