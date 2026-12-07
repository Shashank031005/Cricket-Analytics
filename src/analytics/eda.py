import numpy as np
import pandas as pd

from src.analytics.tables import DS_FORMAT, add_phase, over_table, regular

MIN_BALLS = {"ipl": 600, "t20i": 300, "t20_wc": 150, "odi": 1500, "odi_wc": 300}
MIN_INNINGS = {"ipl": 25, "t20i": 15, "t20_wc": 8, "odi": 30, "odi_wc": 8}
MIN_BOWL_BALLS = {"ipl": 600, "t20i": 300, "t20_wc": 150, "odi": 1200, "odi_wc": 300}
BIN = {"T20": 20, "ODI": 25}


def records(df):
    return df.astype(object).where(df.notna(), None).to_dict("records")


def hist(values, width, lo=0):
    v = pd.Series(values).dropna()
    edges = np.arange(lo, v.max() + width, width)
    counts, edges = np.histogram(v, bins=edges)
    return {"edges": edges.tolist(), "counts": counts.tolist(), "n": int(len(v))}


def describe(values):
    v = pd.Series(values).dropna()
    q = v.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": int(len(v)), "mean": round(float(v.mean()), 2), "std": round(float(v.std()), 2),
            "min": float(v.min()), "p05": float(q[0.05]), "p25": float(q[0.25]), "median": float(q[0.5]),
            "p75": float(q[0.75]), "p95": float(q[0.95]), "max": float(v.max())}


def match_stats(m):
    m = m.copy()
    m["season"] = m["season"].astype(str)
    win = m[m.result.fillna("win") == "win"]
    out = {"matches_per_season": records(m.groupby("season").size().reset_index(name="matches")),
           "top_teams": records(pd.concat([m.team1, m.team2]).value_counts().head(20).rename_axis("team")
                                .reset_index(name="matches")),
           "result_distribution": m.result.fillna("derived/unknown").value_counts().to_dict(),
           "toss_decision": m.toss_decision.dropna().value_counts().to_dict()}
    tw = win.dropna(subset=["toss_winner", "winner"])
    if len(tw):
        out["toss_winner_wins_match"] = {"matches": int(len(tw)), "rate": round(float((tw.toss_winner == tw.winner).mean()), 4)}
    v = win.dropna(subset=["inn1_team", "winner"])
    if len(v):
        bf = (v.winner == v.inn1_team)
        out["batting_first_win_rate"] = {"matches": int(len(v)), "rate": round(float(bf.mean()), 4)}
        out["batting_first_win_by_season"] = records(
            v.assign(bf=bf).groupby("season").agg(matches=("bf", "size"), rate=("bf", "mean")).round(4).reset_index())
    return out


def innings_stats(inn, ds):
    fmt = DS_FORMAT[ds]
    inn = inn[(inn.innings <= 2)].copy()
    balls = inn.legal_balls.fillna(inn.deliveries)
    inn["run_rate"] = inn.runs / (balls / 6)
    inn["boundary_pct"] = (inn.fours * 4 + inn.sixes * 6) / inn.runs.replace(0, np.nan) * 100
    inn["season"] = pd.to_datetime(inn.date).dt.year
    out = {"score_hist": {int(k): hist(g.runs, BIN[fmt]) for k, g in inn.groupby("innings")},
           "score_summary": {int(k): describe(g.runs) for k, g in inn.groupby("innings")},
           "wickets_hist": {int(k): g.wickets.value_counts().sort_index().to_dict() for k, g in inn.groupby("innings")},
           "run_rate_summary": {int(k): describe(g.run_rate) for k, g in inn.groupby("innings")},
           "mean_score_by_season": records(inn.groupby(["season", "innings"]).runs.mean().round(2).reset_index()),
           "score_boxplot": {int(k): g.runs.tolist() for k, g in inn.groupby("innings")}}
    return out


def over_progression(d, ds):
    ot = over_table(regular(d))
    ot = ot[ot.over <= (20 if DS_FORMAT[ds] == "T20" else 50)]
    g = ot.groupby(["innings", "over"]).agg(runs=("runs", "mean"), wickets=("wickets", "mean"),
                                            n=("runs", "size")).round(3).reset_index()
    g = g[g.innings <= 2]
    g["cum_runs"] = g.groupby("innings").runs.cumsum().round(2)
    return records(g)


def phase_stats(d, ds):
    d = add_phase(regular(d), ds)
    legal = d["legal"].astype("boolean").fillna(d.runs_extras == 0).astype(bool)
    d = d.assign(_l=legal, _b=d.runs_batter.isin([4, 6]), _d=legal & (d.runs_total == 0))
    g = d.groupby(["phase", "innings"], observed=True).agg(
        runs=("runs_total", "sum"), balls=("_l", "sum"), wickets=("is_wicket", "sum"),
        boundaries=("_b", "sum"), dots=("_d", "sum")).reset_index()
    g = g[g.innings <= 2]
    g["run_rate"] = (g.runs / g.balls * 6).round(3)
    g["wickets_per_over"] = (g.wickets / g.balls * 6).round(3)
    g["boundary_pct"] = (g.boundaries / g.balls * 100).round(2)
    g["dot_pct"] = (g.dots / g.balls * 100).round(2)
    g["phase"] = g["phase"].astype(str)
    return records(g)


def season_trends(d, inn_matches):
    d = regular(d)
    legal = d["legal"].astype("boolean").fillna(d.runs_extras == 0).astype(bool)
    d = d.assign(season=pd.to_datetime(d.date).dt.year, _l=legal, _four=d.runs_batter == 4,
                 _six=d.runs_batter == 6, _dot=legal & (d.runs_total == 0))
    g = d.groupby("season").agg(runs=("runs_total", "sum"), balls=("_l", "sum"), wickets=("is_wicket", "sum"),
                                fours=("_four", "sum"), sixes=("_six", "sum"), dots=("_dot", "sum"),
                                matches=("uid", "nunique")).reset_index()
    g["run_rate"] = (g.runs / g.balls * 6).round(3)
    g["boundary_pct"] = ((g.fours + g.sixes) / g.balls * 100).round(2)
    g["six_per_match"] = (g.sixes / g.matches).round(2)
    g["dot_pct"] = (g.dots / g.balls * 100).round(2)
    g["wickets_per_match"] = (g.wickets / g.matches).round(2)
    return records(g[["season", "matches", "run_rate", "boundary_pct", "six_per_match", "dot_pct", "wickets_per_match"]])


def batting_stats(bi, d, ds):
    p = bi.groupby("batter").agg(innings=("runs", "size"), runs=("runs", "sum"), balls=("balls", "sum"),
                                 fours=("fours", "sum"), sixes=("sixes", "sum"), dots=("dots", "sum"),
                                 outs=("out", "sum"), sd=("runs", "std"), best=("runs", "max")).reset_index()
    p["average"] = (p.runs / p.outs.replace(0, np.nan)).round(2)
    p["strike_rate"] = (p.runs / p.balls * 100).round(2)
    p["boundary_pct"] = ((p.fours + p.sixes) / p.balls * 100).round(2)
    p["dot_pct"] = (p.dots / p.balls * 100).round(2)
    p["cv"] = (p.sd / (p.runs / p.innings)).round(3)
    q = p[(p.balls >= MIN_BALLS[ds]) & (p.innings >= MIN_INNINGS[ds])]
    cols = ["batter", "innings", "runs", "balls", "average", "strike_rate", "boundary_pct", "dot_pct", "cv"]
    dis = regular(d)
    dis = dis[dis.is_wicket & dis.wicket_kind.notna()].wicket_kind.value_counts().head(10).to_dict()
    return {"min_balls": MIN_BALLS[ds], "min_innings": MIN_INNINGS[ds], "qualified_batters": int(len(q)),
            "total_batters": int(len(p)),
            "top_runs": records(q.nlargest(15, "runs")[cols]),
            "top_strike_rate": records(q.nlargest(15, "strike_rate")[cols]),
            "most_consistent": records(q.nsmallest(15, "cv")[cols]),
            "strike_rate_hist": hist(q.strike_rate, 10, 0), "average_hist": hist(q.average.fillna(0), 5, 0),
            "innings_runs_hist": hist(bi.runs, 10), "dismissal_types": dis,
            "innings_runs_summary": describe(bi.runs), "scatter": records(q[["batter", "average", "strike_rate", "runs"]])}


def bowling_stats(bo, d, ds):
    p = bo.groupby("bowler").agg(innings=("balls", "size"), balls=("balls", "sum"), runs=("runs", "sum"),
                                 wickets=("wickets", "sum"), dots=("dots", "sum"),
                                 boundaries=("boundaries", "sum")).reset_index()
    p["economy"] = (p.runs / p.balls * 6).round(2)
    p["average"] = (p.runs / p.wickets.replace(0, np.nan)).round(2)
    p["strike_rate"] = (p.balls / p.wickets.replace(0, np.nan)).round(2)
    p["dot_pct"] = (p.dots / p.balls * 100).round(2)
    p["boundary_pct"] = (p.boundaries / p.balls * 100).round(2)
    q = p[p.balls >= MIN_BOWL_BALLS[ds]]
    cols = ["bowler", "innings", "balls", "wickets", "economy", "average", "strike_rate", "dot_pct", "boundary_pct"]
    wk = regular(d)
    wk = wk[wk.is_wicket & wk.wicket_kind.notna()].wicket_kind.value_counts().head(10).to_dict()
    return {"min_balls": MIN_BOWL_BALLS[ds], "qualified_bowlers": int(len(q)), "total_bowlers": int(len(p)),
            "top_wickets": records(q.nlargest(15, "wickets")[cols]),
            "best_economy": records(q.nsmallest(15, "economy")[cols]),
            "economy_hist": hist(q.economy, 0.5, 2), "wickets_per_innings_hist": bo.wickets.value_counts().sort_index().to_dict(),
            "wicket_types": wk, "scatter": records(q[["bowler", "economy", "strike_rate", "wickets"]].dropna())}


def match_relative(bi, ds):
    b = bi[bi.balls >= 1].copy()
    g = b.groupby(["uid", "innings"])
    n = g.runs.transform("size")
    b["peer_mean"] = (g.runs.transform("sum") - b.runs) / (n - 1).replace(0, np.nan)
    b["peer_std"] = g.runs.transform("std")
    b["runs_z"] = (b.runs - g.runs.transform("mean")) / b.peer_std.replace(0, np.nan)
    b["runs_pct"] = g.runs.rank(pct=True)
    b["sr_pct"] = b.groupby(["uid", "innings"]).strike_rate.rank(pct=True)
    p = b.groupby("batter").agg(innings=("runs", "size"), mean_z=("runs_z", "mean"), mean_pct=("runs_pct", "mean"),
                                mean_sr_pct=("sr_pct", "mean"), runs=("runs", "sum")).reset_index()
    p = p[p.innings >= MIN_INNINGS[ds]].round(3)
    return {"min_innings": MIN_INNINGS[ds], "players": int(len(p)),
            "top_relative_runs": records(p.nlargest(15, "mean_z")), "hist_mean_z": hist(p.mean_z + 3, 0.1, 0) if len(p) else {}}


def venue_stats(matches, attrs):
    m = matches[matches.venue_id.notna() & matches.inn1_runs.notna()]
    total = len(matches)
    g = m.groupby("venue_id").agg(matches=("uid", "size"), avg_first_innings=("inn1_runs", "mean"),
                                  chase_win_rate=("chase_success", "mean")).reset_index()
    g = g[g.matches >= 8].merge(attrs[["venue_id", "canonical_name", "city", "geo_validated", "boundary_validated"]],
                                on="venue_id", how="left").round(3)
    return {"matches_total": int(total), "matches_with_mapped_venue": int(matches.venue_id.notna().sum()),
            "venues_mapped": int(m.venue_id.nunique()), "venues_with_8plus_matches": int(len(g)),
            "venues_with_validated_boundaries": int(g.boundary_validated.fillna(False).sum()),
            "top_scoring": records(g.nlargest(12, "avg_first_innings")),
            "lowest_scoring": records(g.nsmallest(12, "avg_first_innings")),
            "most_matches": records(g.nlargest(12, "matches"))}


def chase_stats(matches, ds):
    m = matches[matches.chase_valid & matches.target.notna()].copy()
    if m.empty:
        return {}
    w = BIN[DS_FORMAT[ds]]
    m["tbin"] = (m.target // w * w).astype(int)
    m["season"] = pd.to_datetime(m.date).dt.year
    return {"chases": int(len(m)), "success_rate": round(float(m.chase_success.mean()), 4),
            "by_target_bin": records(m.groupby("tbin").agg(n=("chase_success", "size"), rate=("chase_success", "mean"))
                                     .query("n >= 5").round(3).reset_index()),
            "by_season": records(m.groupby("season").agg(n=("chase_success", "size"), rate=("chase_success", "mean"))
                                 .round(3).reset_index()),
            "target_hist": hist(m.target, w), "target_summary": describe(m.target)}
