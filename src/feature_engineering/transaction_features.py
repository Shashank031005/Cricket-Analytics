import json

import numpy as np
import pandas as pd

from config.settings import get_settings
from src.analytics.tables import DS_FORMAT, add_phase, load_deliveries, regular

S = get_settings()
RULES = {}


def qbin(series, name, labels=("Low", "Mid", "High")):
    cuts = series.quantile(np.linspace(0, 1, len(labels) + 1)[1:-1]).tolist()
    RULES[name] = {"type": "quantile", "cuts": [round(c, 3) for c in cuts], "labels": list(labels)}
    edges = [-np.inf] + cuts + [np.inf]
    return pd.cut(series, edges, labels=list(labels), duplicates="drop").astype(str)


def fbin(series, name, edges, labels):
    RULES[name] = {"type": "fixed", "cuts": edges, "labels": list(labels)}
    return pd.cut(series, [-np.inf] + list(edges) + [np.inf], labels=list(labels)).astype(str)


def to_transactions(df, columns):
    return [frozenset(f"{c}={v}" for c, v in zip(columns, row)) for row in df[columns].itertuples(index=False)]


def innings_profile(ds):
    inn = pd.read_pickle(S.processed_dir / "innings.pkl.gz")
    m = pd.read_pickle(S.processed_dir / "matches.pkl.gz").set_index("uid")
    d = inn[(inn.dataset == ds) & (inn.innings <= 2)].copy()
    d["chase_success"] = d.uid.map(dict(zip(m.index, m.chase_success)))
    d = d.dropna(subset=["chase_success"])
    balls = d.legal_balls.fillna(d.deliveries)
    d["rr"] = d.runs / (balls / 6)
    d["bound"] = (d.fours * 4 + d.sixes * 6) / d.runs.replace(0, np.nan)
    d["dotp"] = d.dots / d.deliveries
    out = pd.DataFrame({"Format": DS_FORMAT[ds], "Innings": d.innings.astype(str)}, index=d.index)
    for k, g in d.groupby("innings"):
        idx = g.index
        out.loc[idx, "Total"] = qbin(g.runs, f"{ds}.inn{k}.total")
        out.loc[idx, "RunRate"] = qbin(g.rr, f"{ds}.inn{k}.run_rate")
        out.loc[idx, "BoundaryShare"] = qbin(g.bound.fillna(0), f"{ds}.inn{k}.boundary_share")
        out.loc[idx, "DotShare"] = qbin(g.dotp, f"{ds}.inn{k}.dot_share")
    out["Wickets"] = fbin(d.wickets, f"{ds}.wickets", [3, 6], ["Few", "Some", "Many"])
    out["Result"] = np.where(d.innings == 2, np.where(d.chase_success == 1, "ChaseWon", "ChaseLost"),
                             np.where(d.chase_success == 0, "BatFirstWon", "BatFirstLost"))
    return to_transactions(out, list(out.columns))


def batter_profile(ds):
    bi = pd.read_pickle(S.features_dir / "batter_innings.pkl.gz")
    b = bi[(bi.dataset == ds) & (bi.balls >= 10)].copy()
    fmt = DS_FORMAT[ds]
    cuts = [1, 6, 15] if fmt == "T20" else [1, 10, 40]
    out = pd.DataFrame({"Format": fmt}, index=b.index)
    out["Role"] = fbin(b.first_over, f"{ds}.role", cuts, ["Opener", "Top", "Middle", "Late"])
    out["StrikeRate"] = qbin(b.strike_rate, f"{ds}.sr")
    out["DotShare"] = qbin(b.dots / b.balls, f"{ds}.bat_dot")
    out["BoundaryShare"] = qbin((b.fours + b.sixes) / b.balls, f"{ds}.bat_boundary")
    out["Runs"] = qbin(b.runs, f"{ds}.runs", ("Low", "Mid", "High"))
    out["Dismissal"] = np.where(b.out, "Out", "NotOut")
    return to_transactions(out, list(out.columns))


def chase_state(ds):
    st = pd.read_pickle(S.features_dir / f"chase_states_{ds}.pkl.gz")
    st = st[st.balls_elapsed % 6 == 0]
    fmt = DS_FORMAT[ds]
    r = [6, 9, 12] if fmt == "T20" else [4.5, 6.5, 8.5]
    out = pd.DataFrame({"Format": fmt}, index=st.index)
    out["Phase"] = st.phase
    out["RequiredRate"] = fbin(st.rrr, f"{ds}.rrr", r, ["Low", "Moderate", "High", "VeryHigh"])
    out["WicketsLeft"] = fbin(st.wickets_remaining, f"{ds}.wkts_rem", [3, 6], ["Low", "Mid", "High"])
    out["CurrentRate"] = qbin(st.crr, f"{ds}.crr")
    out["RateGap"] = fbin(st.rr_diff, f"{ds}.rr_diff", [-1.5, 1.5], ["Behind", "Level", "Ahead"])
    out["Outcome"] = np.where(st.chase_success == 1, "ChaseSuccess", "ChaseFail")
    return to_transactions(out, list(out.columns))


def bowling_phase(ds):
    d = add_phase(regular(load_deliveries(ds)), ds)
    m = pd.read_pickle(S.processed_dir / "matches.pkl.gz").set_index("uid")
    legal = d["legal"].astype("boolean").fillna(d.runs_extras == 0).astype(bool)
    d = d.assign(_l=legal, _w=d.is_wicket & d.wicket_kind.isin(["bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket"]),
                 _d=legal & (d.runs_total == 0), _b=d.runs_batter.isin([4, 6]))
    g = d.groupby(["uid", "innings", "bowler", "phase"], observed=True).agg(
        balls=("_l", "sum"), runs=("runs_total", "sum"), wk=("_w", "sum"), dots=("_d", "sum"), bd=("_b", "sum"),
        team=("bowling_team", "first")).reset_index()
    g = g[(g.balls >= 6) & (g.phase != "other")]
    cs = dict(zip(m.index, m.chase_success))
    chase = g.uid.map(cs)
    bowl_win = np.where(g.innings == 1, chase == 1, chase == 0)
    out = pd.DataFrame({"Format": DS_FORMAT[ds]}, index=g.index)
    out["Phase"] = g.phase.astype(str)
    out["Economy"] = qbin(g.runs / g.balls * 6, f"{ds}.bowl_econ")
    out["DotShare"] = qbin(g.dots / g.balls, f"{ds}.bowl_dot")
    out["Wickets"] = fbin(g.wk, f"{ds}.bowl_wk", [0, 1], ["None", "One", "Multiple"])
    out["BoundaryShare"] = qbin(g.bd / g.balls, f"{ds}.bowl_bound")
    out["TeamResult"] = np.where(chase.isna(), "NoResult", np.where(bowl_win, "BowlingTeamWon", "BowlingTeamLost"))
    return to_transactions(out[out.TeamResult != "NoResult"], list(out.columns))


def build_all():
    out_dir = S.transactions_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = {"A_innings_ipl": innings_profile("ipl"), "A_innings_t20i": innings_profile("t20i"),
            "A_innings_odi": innings_profile("odi"), "B_batter_ipl": batter_profile("ipl"),
            "B_batter_t20i": batter_profile("t20i"), "C_chase_ipl": chase_state("ipl"),
            "C_chase_t20i": chase_state("t20i"), "C_chase_odi": chase_state("odi"),
            "D_bowling_ipl": bowling_phase("ipl"), "D_bowling_t20i": bowling_phase("t20i")}
    pd.to_pickle(sets, out_dir / "transactions.pkl.gz")
    (out_dir / "bin_rules.json").write_text(json.dumps(RULES, indent=1), encoding="utf-8")
    return {k: len(v) for k, v in sets.items()}
