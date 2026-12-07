import numpy as np
import pandas as pd

from config.settings import get_settings
from src.analytics.tables import add_phase, load_deliveries, regular

S = get_settings()


def batter_entities(ds, min_balls):
    d = add_phase(regular(load_deliveries(ds)), ds)
    legal = d["legal"].astype("boolean").fillna(d.runs_extras == 0).astype(bool)
    d = d.assign(_l=legal)
    d = d[d._l]
    g = d.groupby("batter")
    base = g.agg(balls=("runs_batter", "size"), runs=("runs_batter", "sum"),
                 fours=("runs_batter", lambda s: (s == 4).sum()), sixes=("runs_batter", lambda s: (s == 6).sum()),
                 dots=("runs_total", lambda s: (s == 0).sum()))
    ph = d.groupby(["batter", "phase"], observed=True).agg(b=("runs_batter", "size"), r=("runs_batter", "sum")).unstack(fill_value=0)
    ph.columns = pd.MultiIndex.from_tuples([(a,str(b)) for a,b in ph.columns])
    bi = pd.read_pickle(S.features_dir / "batter_innings.pkl.gz")
    bi = bi[bi.dataset == ds].groupby("batter").agg(innings=("runs", "size"), outs=("out", "sum"), sd=("runs", "std"),
                                                      mean_pos=("first_over", "mean"))
    f = base.join(bi)
    f = f[(f.balls >= min_balls) & (f.innings >= 10)].copy()
    f["avg_runs_innings"] = f.runs / f.innings
    f["strike_rate"] = f.runs / f.balls * 100
    f["boundary_pct"] = (f.fours + f.sixes) / f.balls * 100
    f["dot_pct"] = f.dots / f.balls * 100
    f["consistency_cv"] = f.sd / f.avg_runs_innings
    for p in ("powerplay", "middle", "death"):
        f[f"{p}_share"] = ph["b"][p].reindex(f.index) / f.balls
    f["death_sr"] = (ph["r"]["death"] / ph["b"]["death"].replace(0, np.nan) * 100).reindex(f.index)
    cols = ["avg_runs_innings", "strike_rate", "boundary_pct", "dot_pct", "consistency_cv", "powerplay_share",
            "death_share", "death_sr", "mean_pos"]
    out = f[cols].copy()
    out["death_sr"] = out.death_sr.fillna(out.strike_rate)
    return out.dropna()


def bowler_entities(ds, min_balls):
    d = add_phase(regular(load_deliveries(ds)), ds)
    legal = d["legal"].astype("boolean").fillna(d.runs_extras == 0).astype(bool)
    d = d.assign(_l=legal, _w=d.is_wicket & d.wicket_kind.isin(["bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket"]),
                 _b=d.runs_batter.isin([4, 6]))
    bo = pd.read_pickle(S.features_dir / "bowler_innings.pkl.gz")
    bo = bo[bo.dataset == ds]
    g = d[d._l].groupby("bowler")
    base = g.agg(balls=("runs_total", "size"), runs=("runs_total", "sum"), dots=("runs_total", lambda s: (s == 0).sum()),
                 bd=("_b", "sum"))
    wk = d.groupby("bowler")._w.sum().rename("wickets")
    ph = d[d._l].groupby(["bowler", "phase"], observed=True).agg(b=("runs_total", "size"), r=("runs_total", "sum")).unstack(fill_value=0)
    inn = bo.groupby("bowler").agg(innings=("balls", "size"), econ_sd=("economy", "std"))
    f = base.join(wk).join(inn)
    f = f[(f.balls >= min_balls) & (f.innings >= 10)].copy()
    f["economy"] = f.runs / f.balls * 6
    f["average"] = f.runs / f.wickets.replace(0, np.nan)
    f["strike_rate"] = f.balls / f.wickets.replace(0, np.nan)
    f["dot_pct"] = f.dots / f.balls * 100
    f["boundary_pct"] = f.bd / f.balls * 100
    f["wickets_per_innings"] = f.wickets / f.innings
    f["economy_cv"] = f.econ_sd / f.economy
    f["powerplay_share"] = ph["b"]["powerplay"].reindex(f.index) / f.balls
    f["death_share"] = ph["b"]["death"].reindex(f.index) / f.balls
    f["death_economy"] = (ph["r"]["death"] / ph["b"]["death"].replace(0, np.nan) * 6).reindex(f.index)
    cols = ["economy", "average", "strike_rate", "dot_pct", "boundary_pct", "wickets_per_innings", "economy_cv",
            "powerplay_share", "death_share", "death_economy"]
    out = f[cols].copy()
    out["death_economy"] = out.death_economy.fillna(out.economy)
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def team_entities():
    inn = pd.read_pickle(S.processed_dir / "innings.pkl.gz")
    m = pd.read_pickle(S.processed_dir / "matches.pkl.gz").set_index("uid")
    i = inn[(inn.dataset == "ipl") & (inn.innings <= 2)].copy()
    i["season"] = pd.to_datetime(i.date).dt.year
    d = add_phase(regular(load_deliveries("ipl")), "ipl")
    d["season"] = pd.to_datetime(d.date).dt.year
    d["team"] = d.batting_team.astype(str)
    ph = d.groupby(["team", "season", "phase"], observed=True).agg(r=("runs_total", "sum"), b=("runs_total", "size")).unstack(fill_value=0)
    ph.columns = pd.MultiIndex.from_tuples([(a, str(b)) for a, b in ph.columns],names=ph.columns.names)
    g = i.groupby(["batting_team", "season"]).agg(matches=("uid", "nunique"), runs=("runs", "mean"), runs_sd=("runs", "std"),
                                                  wickets=("wickets", "mean"), fours=("fours", "sum"), sixes=("sixes", "sum"),
                                                  dots=("dots", "sum"), deliveries=("deliveries", "sum"))
    g.index.names = ["team", "season"]
    g = g.join(ph["r"].add_prefix("runs_")).join(ph["b"].add_prefix("balls_"))
    cs = pd.DataFrame({"uid": i[i.innings == 2].uid, "team": i[i.innings == 2].batting_team, "season": i[i.innings == 2].season})
    cs["win"] = cs.uid.map(m.chase_success)
    chase = cs.groupby(["team", "season"]).win.mean().rename("chase_success")
    g = g[g.matches >= 8].join(chase)
    out = pd.DataFrame({"run_rate": g.runs / 20, "wickets_lost": g.wickets, "boundary_pct": (g.fours + g.sixes) / g.deliveries * 100,
                        "dot_pct": g.dots / g.deliveries * 100,
                        "powerplay_rr": g.runs_powerplay / g.balls_powerplay * 6, "death_rr": g.runs_death / g.balls_death * 6,
                        "consistency_cv": g.runs_sd / g.runs, "chase_success": g.chase_success})
    out.index = [f"{t} {s}" for t, s in out.index]
    return out.dropna()


def innings_entities(ds="ipl"):
    d = add_phase(regular(load_deliveries(ds)), ds)
    d = d[d.innings <= 2]
    g = d.groupby(["uid", "innings", "phase"], observed=True).runs_total.sum().unstack(fill_value=0)
    g.columns = pd.Index(g.columns.astype(str), name=g.columns.name)
    t = d.groupby(["uid", "innings"]).agg(total=("runs_total", "sum"), wickets=("is_wicket", "sum"), n=("runs_total", "size"),
                                          fours=("runs_batter", lambda s: (s == 4).sum()), sixes=("runs_batter", lambda s: (s == 6).sum()))
    f = t.join(g)
    out = pd.DataFrame({"total": f.total, "wickets": f.wickets, "run_rate": f.total / f.n * 6,
                        "powerplay_share": f.powerplay / f.total, "death_share": f.death / f.total,
                        "boundary_share": (f.fours * 4 + f.sixes * 6) / f.total,
                        "acceleration": (f.death / 5) / ((f.middle / 9).replace(0, np.nan))})
    out.index = [f"{u}|inn{i}" for u, i in out.index]
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def chase_state_entities(ds="ipl", n=6000):
    st = pd.read_pickle(S.features_dir / f"chase_states_{ds}.pkl.gz")
    st = st[st.balls_elapsed % 6 == 0]
    st = st.sample(min(n, len(st)), random_state=42)
    out = st[["runs_remaining", "balls_remaining", "wickets_remaining", "crr", "rrr", "target"]].copy()
    out["rrr"] = out.rrr.clip(upper=30)
    out.index = [f"{u}|b{int(b)}" for u, b in zip(st.uid, st.balls_elapsed)]
    return out
