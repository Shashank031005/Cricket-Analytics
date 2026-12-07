import joblib
import numpy as np

from config.settings import get_settings
from src.chase_success import snapshot_builder as SB
from src.chase_success.historical_similarity import similar

S = get_settings()
_MODELS = {}
OVERS = {"T20": 20, "ODI": 50}


class InvalidState(ValueError):
    def __init__(self, errors):
        super().__init__("; ".join(errors))
        self.errors = errors


def load(ds):
    if ds not in _MODELS:
        path = S.models_dir / "chase_success" / f"{ds}.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"model not trained for {ds}")
        _MODELS[ds] = joblib.load(path)
    return _MODELS[ds]


def balls_from_overs(overs):
    whole = int(overs)
    part = round((overs - whole) * 10)
    if part > 5 or part < 0:
        raise InvalidState([f"overs value {overs} is invalid (ball part must be 0-5, e.g. 10.3)"])
    return whole * 6 + part


def validate(ds, target, runs_scored, wickets_lost, overs=None, balls=None):
    errors = []
    if ds not in SB.FORMAT_LABEL:
        raise InvalidState([f"unknown format '{ds}'"])
    fmt = "T20" if ds in ("ipl", "t20i", "t20_wc") else "ODI"
    limit = SB.LIMIT[fmt]
    try:
        elapsed = balls if balls is not None else balls_from_overs(float(overs))
    except (TypeError, InvalidState) as exc:
        return None, getattr(exc, "errors", ["overs/balls missing or invalid"])
    for name, v in (("target", target), ("runs_scored", runs_scored), ("wickets_lost", wickets_lost)):
        if v is None or float(v) != int(float(v)):
            errors.append(f"{name} must be a whole number")
    if errors:
        return None, errors
    target, runs_scored, wickets_lost = int(target), int(runs_scored), int(wickets_lost)
    if target < 1:
        errors.append("target must be at least 1")
    if runs_scored < 0:
        errors.append("runs scored cannot be negative")
    if not 0 <= wickets_lost <= 9:
        errors.append("wickets lost must be between 0 and 9 for an unfinished chase")
    if elapsed < 1 or elapsed >= limit:
        errors.append(f"overs must be between 0.1 and {OVERS[fmt]}.0 exclusive of the full innings ({SB.FORMAT_LABEL[ds]})")
    if target >= 1 and runs_scored >= target:
        errors.append("score already reaches the target: the chase is complete, not a prediction state")
    if elapsed >= 1 and runs_scored > 7 * elapsed:
        errors.append("score is implausibly high for the balls bowled (more than 7 runs per ball)")
    return (None if errors else {"target": target, "runs_scored": runs_scored, "wickets_lost": wickets_lost, "balls_elapsed": elapsed}), errors


def features(s, fmt_limit):
    balls_rem = fmt_limit - s["balls_elapsed"]
    runs_rem = s["target"] - s["runs_scored"]
    crr = s["runs_scored"] / (s["balls_elapsed"] / 6)
    rrr = runs_rem / (balls_rem / 6)
    progress = s["balls_elapsed"] / fmt_limit
    return {"target": s["target"], "runs_scored": s["runs_scored"], "wickets_lost": s["wickets_lost"], "wickets_remaining": 10 - s["wickets_lost"],
            "balls_elapsed": s["balls_elapsed"], "balls_remaining": balls_rem, "runs_remaining": runs_rem, "crr": crr, "rrr": rrr,
            "rr_diff": crr - rrr, "score_progress": s["runs_scored"] / s["target"], "wicket_pressure": s["wickets_lost"] / (progress + 0.05),
            "last18": min(s["runs_scored"], crr * 3)}


def probability(bundle, feats):
    x = bundle["imputer"].transform(np.array([[feats[f] for f in SB.FEATURES]], float))
    return float(np.clip(bundle["model"].predict_proba(x)[0, 1], 0.001, 0.999))


def predict(ds, target, runs_scored, wickets_lost, overs=None, balls=None, chasing_team=None, bowling_team=None, venue=None):
    state, errors = validate(ds, target, runs_scored, wickets_lost, overs, balls)
    if errors:
        raise InvalidState(errors)
    fmt = "T20" if ds in ("ipl", "t20i", "t20_wc") else "ODI"
    bundle = load(ds)
    feats = features(state, SB.LIMIT[fmt])
    p = probability(bundle, feats)
    limit = SB.LIMIT[fmt]
    influence = []
    scenarios = [("10 more runs scored", dict(runs_scored=state["runs_scored"] + 10)),
                 ("10 fewer runs scored", dict(runs_scored=state["runs_scored"] - 10)),
                 ("one more wicket lost", dict(wickets_lost=state["wickets_lost"] + 1)),
                 ("one fewer wicket lost", dict(wickets_lost=state["wickets_lost"] - 1))]
    for label, change in scenarios:
        alt = state | change
        if alt["runs_scored"] < 0 or alt["runs_scored"] >= alt["target"] or not 0 <= alt["wickets_lost"] <= 9:
            continue
        influence.append({"scenario": label, "probability": round(probability(bundle, features(alt, limit)), 4),
                          "change": round(probability(bundle, features(alt, limit)) - p, 4)})
    meta = bundle["meta"]
    return {"format": SB.FORMAT_LABEL[ds], "success_probability": round(p, 4), "failure_probability": round(1 - p, 4),
            "model": meta["model"], "input_state": state | {"chasing_team": chasing_team, "bowling_team": bowling_team, "venue": venue},
            "situation": {"current_run_rate": round(feats["crr"], 2), "required_run_rate": round(feats["rrr"], 2),
                          "runs_remaining": feats["runs_remaining"], "balls_remaining": feats["balls_remaining"],
                          "wickets_remaining": feats["wickets_remaining"]},
            "calibration": {"test_ece": meta["test_metrics"]["ece"], "test_brier": meta["test_metrics"]["brier"],
                            "test_roc_auc": meta["test_metrics"]["roc_auc"], "test_chases": meta["test_chases"],
                            "note": "Expected calibration error on held-out chases; probabilities are estimates, not certainties."},
            "what_if_scenarios": influence, "global_feature_importance": meta["permutation_importance_auc_drop"], "similar_states": similar(ds, feats),
            "caveats": meta["caveats"] + ["Chasing team, bowling team and venue are shown for context and are not model inputs."]}


def sensitivity(ds, target, balls_elapsed, wickets_lost, steps=12):
    fmt = "T20" if ds in ("ipl", "t20i", "t20_wc") else "ODI"
    bundle, out = load(ds), []
    lo = int(target * 0.05)
    for runs in np.linspace(lo, min(target - 1, 7 * balls_elapsed), steps).astype(int):
        out.append({"runs_scored": int(runs), "probability": round(probability(bundle, features(
            {"target": target, "runs_scored": int(runs), "wickets_lost": wickets_lost, "balls_elapsed": balls_elapsed}, SB.LIMIT[fmt])), 4)})
    return out
