import numpy as np
import pandas as pd

from config.settings import get_settings
from src.analytics.tables import DS_FORMAT, load_deliveries
from src.ingestion import registry_loader as R

S = get_settings()
LIMIT = {"T20": 120, "ODI": 300}
CHASE_DS = ["ipl", "t20i", "t20_wc", "odi", "odi_wc"]
PHASE_CUTS = {"T20": (36, 90), "ODI": (60, 240)}


def reduced_overs_uids():
    bad = set()
    for ds, tag in (("ipl", "ipl"), ("t20_wc", "t20wc")):
        m = R.load(ds, "matches", men_only=True).df
        short = m[(m.overs_per_side != 20) | (m.target_overs.notna() & (m.target_overs != 20))]
        bad |= {f"{tag}_{i}" for i in short.match_id}
    w = R.load("odi_wc", "deliveries", usecols=["match_id", "target_overs"]).df
    bad |= {f"odiwc_{i}" for i in w[w.target_overs.notna() & (w.target_overs < 50)].match_id.unique()}
    return bad


def phase_of(elapsed, fmt):
    pp, mid = PHASE_CUTS[fmt]
    return np.where(elapsed <= pp, "powerplay", np.where(elapsed <= mid, "middle", "death"))


def build_states(ds, matches, quarantined):
    fmt = DS_FORMAT[ds]
    limit = LIMIT[fmt]
    m = matches[(matches.dataset == ds) & matches.chase_valid & matches.target.notna()]
    m = m[~m.uid.isin(quarantined) & ~m.uid.isin(reduced_overs_uids())]
    d = load_deliveries(ds)
    d = d[(d.innings == 2) & ~d.is_super_over.astype(bool) & d.uid.isin(m.uid)].copy()
    d["runs_scored"] = d.groupby("uid", observed=True).runs_total.cumsum()
    d["wickets_lost"] = d.groupby("uid", observed=True).is_wicket.cumsum()
    d["last18"] = d.groupby("uid", observed=True).runs_total.transform(lambda s: s.rolling(18, min_periods=1).sum())
    if ds == "odi_wc":
        last = d.groupby(["uid", "over"], observed=True).tail(1).copy()
        last["balls_elapsed"] = last["over"].astype(int) * 6
        d = last
    else:
        d["balls_elapsed"] = d["legal_balls_cum"].astype(float)
    info = m.set_index("uid")
    d["target"] = d.uid.map(dict(zip(info.index, info["target"]))).astype(float)
    d["chase_success"] = d.uid.map(dict(zip(info.index, info["chase_success"]))).astype(int)
    d["venue_id"] = d.uid.map(dict(zip(info.index, info["venue_id"])))
    d["match_date"] = d.uid.map(dict(zip(info.index, info["date"])))
    d["format"], d["dataset_id"] = fmt, ds
    d["balls_remaining"] = limit - d.balls_elapsed
    d["runs_remaining"] = d.target - d.runs_scored
    d["wickets_remaining"] = 10 - d.wickets_lost
    keep = (d.runs_remaining > 0) & (d.balls_remaining > 0) & (d.wickets_remaining > 0) & (d.balls_elapsed >= 1)
    d = d[keep].copy()
    overs_done = d.balls_elapsed / 6
    d["crr"] = d.runs_scored / overs_done
    d["rrr"] = d.runs_remaining / (d.balls_remaining / 6)
    d["rr_diff"] = d.crr - d.rrr
    d["score_progress"] = d.runs_scored / d.target
    d["innings_progress"] = d.balls_elapsed / limit
    d["wicket_pressure"] = d.wickets_lost / (d.innings_progress + 0.05)
    d["phase"] = phase_of(d.balls_elapsed, fmt)
    d["chasing_team"] = d.batting_team.astype(str)
    d["bowling_team"] = d.bowling_team.astype(str)
    d["season"] = pd.to_datetime(d.match_date).dt.year
    cols = ["uid", "dataset_id", "format", "match_date", "season", "chasing_team", "bowling_team", "venue_id",
            "target", "runs_scored", "wickets_lost", "wickets_remaining", "balls_elapsed", "balls_remaining",
            "runs_remaining", "crr", "rrr", "rr_diff", "score_progress", "innings_progress", "wicket_pressure",
            "last18", "phase", "chase_success"]
    return d[cols].reset_index(drop=True)


def build_all():
    matches = pd.read_pickle(S.processed_dir / "matches.pkl.gz")
    quarantined = set(pd.read_csv(S.project_root / "data" / "mappings" / "quarantined_innings.csv").uid)
    S.features_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for ds in CHASE_DS:
        st = build_states(ds, matches, quarantined)
        st.to_pickle(S.features_dir / f"chase_states_{ds}.pkl.gz")
        summary[ds] = {"states": len(st), "chases": int(st.uid.nunique()),
                       "success_rate_matches": round(float(st.groupby("uid").chase_success.first().mean()), 4)}
    return summary
