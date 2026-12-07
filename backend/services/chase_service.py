import pandas as pd

from backend.services.common import STATS, BadRequest, S, check_format, read_json
from src.chase_success import predictor as P
from src.chase_success import snapshot_builder as SB
from src.chase_success.historical_similarity import similar

CHASE = ["ipl", "t20i", "t20_wc", "odi", "odi_wc"]
_STATES = {}
_MATCH = {}


def formats():
    return [{"id": k, "label": v, "overs": 20 if k in ("ipl", "t20i", "t20_wc") else 50} for k, v in SB.FORMAT_LABEL.items()]


def stats(ds):
    check_format(ds, CHASE)
    return read_json(STATS / "chase" / f"{ds}.json")


def impact(ds):
    check_format(ds, CHASE)
    return read_json(STATS / "chase" / f"impact_{ds}.json")


def comparison(ds):
    check_format(ds, CHASE)
    return read_json(S.experiments_dir / "chase_success" / f"{ds}_comparison.json")


def model_info(ds):
    check_format(ds, CHASE)
    meta = P.load(ds)["meta"]
    return meta


def predict(ds, **kw):
    check_format(ds, CHASE)
    return P.predict(ds, **kw)


def _states(ds):
    if ds not in _STATES:
        _STATES[ds] = SB.over_end(SB.load_states(ds))
    return _STATES[ds]


def situation(ds, target, runs_scored, wickets_lost, balls_elapsed, tolerance=0.15):
    check_format(ds, CHASE)
    state, errors = P.validate(ds, target, runs_scored, wickets_lost, balls=balls_elapsed)
    if errors:
        raise P.InvalidState(errors)
    st = _states(ds)
    fmt = "T20" if ds in ("ipl", "t20i", "t20_wc") else "ODI"
    f = P.features(state, SB.LIMIT[fmt])
    box = st[(st.balls_elapsed.between(balls_elapsed - 6, balls_elapsed + 6)) & (st.wickets_lost.between(wickets_lost - 1, wickets_lost + 1)) &
             (st.rrr.between(f["rrr"] * (1 - tolerance), f["rrr"] * (1 + tolerance)))]
    n = int(box.uid.nunique())
    return {"state": f | {"balls_elapsed": balls_elapsed}, "matched_states": int(len(box)), "matched_chases": n,
            "empirical_success_rate": round(float(box.groupby("uid").chase_success.first().mean()), 4) if n >= 10 else None,
            "note": "Empirical rate among historical over-end states within +/-6 balls, +/-1 wicket and +/-15% required rate." if n >= 10
            else "Fewer than 10 comparable chases: no empirical rate shown.",
            "distribution": {"success_runs_remaining_median": float(box[box.chase_success == 1].runs_remaining.median()) if (box.chase_success == 1).any() else None,
                             "failure_runs_remaining_median": float(box[box.chase_success == 0].runs_remaining.median()) if (box.chase_success == 0).any() else None}}


def examples(ds, team=None, outcome=None, limit=25):
    check_format(ds, CHASE)
    st = SB.load_states(ds)
    if "meta" not in _MATCH:
        _MATCH["meta"] = pd.read_pickle(S.processed_dir / "matches.pkl.gz").set_index("uid")
    m = _MATCH["meta"]
    c = st.groupby("uid").agg(team=("chasing_team", "first"), opp=("bowling_team", "first"), target=("target", "first"), success=("chase_success", "first"),
                              date=("match_date", "first")).reset_index()
    if team:
        c = c[c.team.str.contains(team, case=False, regex=False)]
    if outcome in ("success", "failure"):
        c = c[c.success == (1 if outcome == "success" else 0)]
    c = c.sort_values("date", ascending=False).head(limit)
    rows = []
    for r in c.itertuples():
        mm = m.loc[r.uid]
        rows.append({"match_id": r.uid, "date": str(r.date.date()), "chasing_team": r.team, "opponent": r.opp, "venue": str(mm.venue_raw).split("|")[0],
                     "target": int(r.target), "final_chase_score": None if pd.isna(mm.inn2_runs) else int(mm.inn2_runs),
                     "outcome": "chase successful" if r.success == 1 else "chase failed"})
    return {"format": SB.FORMAT_LABEL[ds], "rows": rows}


def trajectory(ds, match_id):
    st = _states(ds)
    t = st[st.uid == match_id].sort_values("balls_elapsed")
    if t.empty:
        raise BadRequest("match not found among chase states")
    return [{"balls_elapsed": int(r.balls_elapsed), "runs_scored": int(r.runs_scored), "wickets_lost": int(r.wickets_lost), "required_rate": round(float(r.rrr), 2),
             "current_rate": round(float(r.crr), 2), "probability": round(P.probability(P.load(ds), {f: getattr(r, f) for f in SB.FEATURES}), 4)} for r in t.itertuples()]


def similar_states(ds, target, runs_scored, wickets_lost, overs=None, balls=None, k=5):
    state, errors = P.validate(ds, target, runs_scored, wickets_lost, overs, balls)
    if errors:
        raise P.InvalidState(errors)
    fmt = "T20" if ds in ("ipl", "t20i", "t20_wc") else "ODI"
    return similar(ds, P.features(state, SB.LIMIT[fmt]), k)
