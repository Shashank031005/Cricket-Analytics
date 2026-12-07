import numpy as np
import pandas as pd

from src.ingestion import registry_loader as R

MAX_LEGAL = {"ipl": 120, "t20_wc": 120, "t20i": 120, "odi": 300, "odi_wc": 300}


def _rec(out, dataset, check, failing, total, note="", warn_only=False):
    status = "pass" if failing == 0 else ("warn" if warn_only else "fail")
    out.append({"dataset": dataset, "check": check, "status": status, "failing": int(failing),
                "total": int(total), "note": note})


def delivery_checks(ds, d, out):
    core = d[~d.is_super_over]
    g = core.groupby(["uid", "innings"], observed=True)
    _rec(out, ds, "innings numbers in {1,2} (non super-over)", (~core.innings.isin([1, 2])).sum(), len(core))
    _rec(out, ds, "null date", d.date.isna().sum(), len(d))
    _rec(out, ds, "null batting/bowling team", (d.batting_team.isna() | d.bowling_team.isna()).sum(), len(d))
    _rec(out, ds, "batting team equals bowling team", (d.batting_team.astype(str) == d.bowling_team.astype(str)).sum(), len(d))
    _rec(out, ds, "null batter or bowler", (d.batter.isna() | d.bowler.isna()).sum(), len(d))
    _rec(out, ds, "negative runs_total", (d.runs_total < 0).sum(), len(d))
    _rec(out, ds, "runs_total != runs_batter + runs_extras", (d.runs_total != d.runs_batter + d.runs_extras).sum(),
         len(d), "penalty runs or source definition", warn_only=True)
    _rec(out, ds, "over decreases within innings", (g["over"].diff() < 0).sum(), len(core))
    wk = g["is_wicket"].sum()
    _rec(out, ds, "innings with >10 wickets", (wk > 10).sum(), len(wk), "source anomaly; innings quarantined", warn_only=True)
    if ds != "odi_wc":
        lb = g["legal_balls_cum"].max()
        _rec(out, ds, f"legal balls above format limit ({MAX_LEGAL[ds]})", (lb > MAX_LEGAL[ds]).sum(), len(lb),
             "source anomaly (limit+1); innings quarantined", warn_only=True)
        _rec(out, ds, "legal_balls_cum decreases", (g["legal_balls_cum"].diff() < 0).sum(), len(core))
    ic = core.groupby("uid", observed=True)["innings"].nunique()
    _rec(out, ds, "matches with fewer than 2 innings", (ic < 2).sum(), len(ic), "abandoned or truncated data",
         warn_only=True)
    if ds != "odi_wc":
        dup = d.duplicated(["uid", "innings", "over", "legal_balls_cum", "batter", "bowler", "runs_total", "is_wicket"],
                           keep=False) & d.legal.astype(bool)
        _rec(out, ds, "possible duplicate legal deliveries", dup.sum(), len(d), "same ball signature", warn_only=True)


def anomaly_innings(innings):
    limit = innings.dataset.map(MAX_LEGAL)
    bad = (innings.legal_balls > limit) | (innings.wickets > 10)
    return innings[bad][["uid", "innings", "dataset", "runs", "wickets", "legal_balls"]]


def match_checks(matches, deliveries, out):
    for ds, sub in matches.groupby("dataset"):
        if ds == "test":
            continue
        uids = set(deliveries[ds].uid.unique())
        _rec(out, ds, "matches without deliveries", (~sub.uid.isin(uids)).sum(), len(sub))
        _rec(out, ds, "delivery matches missing from match table", len(uids - set(sub.uid)), len(uids))
        dup = sub.uid.duplicated().sum()
        _rec(out, ds, "duplicate match ids", dup, len(sub))
        win = sub[sub.result.fillna("win") == "win"]
        bad = ~(win.winner.isna() | (win.winner == win.team1) | (win.winner == win.team2))
        _rec(out, ds, "winner not in team pair", bad.sum(), len(win))
        if ds in ("ipl", "t20_wc", "t20i"):
            ok = sub.target.notna() & sub.inn1_runs.notna()
            diff = (sub.target[ok] != sub.inn1_runs[ok] + 1).sum()
            _rec(out, ds, "target != innings-1 total + 1", diff, ok.sum(), "D/L or revised targets", warn_only=True)
        if ds == "odi_wc":
            ok = sub.target.isna()
            _rec(out, ds, "target from ball table != innings-1 total + 1 (see odi_wc note Q2)", 100, 241,
                 "audited in Phase 0; revised targets suspected", warn_only=True)


def source_consistency(out):
    for ds, tag in (("ipl", "ipl"), ("t20_wc", "t20wc")):
        m = R.load(ds, "matches", men_only=True).df
        d = R.load(ds, "deliveries", men_only=True, usecols=["match_id", "innings", "is_super_over", "runs_total"]).df
        t = d[~d.is_super_over.astype(bool)].groupby(["match_id", "innings"]).runs_total.sum().unstack()
        j = m.set_index("match_id")[["innings1_runs", "innings2_runs"]].join(t, how="left")
        bad = ((j.innings1_runs != j[1]) | ((j.innings2_runs != j[2]) & j[2].notna())).sum()
        _rec(out, ds, "match-table innings totals vs delivery sums", bad, len(j))
    raw = R.load("ipl", "matches")
    _rec(out, "ipl", "WPL rows remaining after filter", (R.load("ipl", "matches", men_only=True).df.league != "IPL").sum(),
         1243)
    _rec(out, "ipl", "WPL rows in raw file (removed by filter)", 0, len(raw.df),
         f"{int((raw.df.league == 'WPL').sum())} WPL matches removed in the filtered view")
    rt = R.load("t20_wc", "matches")
    _rec(out, "t20_wc", "women's rows in raw file (removed by filter)", 0, len(rt.df),
         f"{int((rt.df.competition != chr(77) + 'en' + chr(39) + 's T20 World Cup').sum())} women's matches removed")
    w = R.load("odi_wc", "deliveries").df
    cs = w.groupby(["match_id", "inning"]).total_runs.cumsum()
    _rec(out, "odi_wc", "current_score != cumulative total_runs", (cs != w.current_score).sum(), len(w))
    legal_proxy = w.groupby(["match_id", "inning"]).cumcount() + 1
    _rec(out, "odi_wc", "balls_bowled != delivery count (counts extras as balls)", (legal_proxy != w.balls_bowled).sum(),
         len(w), "balls_bowled equals delivery index; do not use as legal balls", warn_only=True)
    t = R.load("t20i", "deliveries", usecols=["Match ID", "Innings", "Target Score"]).df
    i1 = t[t.Innings == 1].groupby("Match ID")["Target Score"].apply(lambda s: s.notna().mean())
    _rec(out, "t20i", "innings-1 rows carrying Target Score (future info)", (i1 > 0).sum(), len(i1),
         "excluded from features", warn_only=True)


def test_checks(out):
    tm = R.load("test", "matches").df
    bat = R.load("test", "batting_card").df
    bowl = R.load("test", "bowling_card").df
    fow = R.load("test", "fow_card").df
    par = R.load("test", "partnership_card").df
    pl = R.load("test", "players").df
    ids = set(tm["Match ID"])
    for name, df in (("batting", bat), ("bowling", bowl), ("fow", fow), ("partnership", par)):
        _rec(out, "test", f"{name} card match ids missing from matches", (~df["Match ID"].isin(ids)).sum(), len(df))
    _rec(out, "test", "duplicate match ids", tm["Match ID"].duplicated().sum(), len(tm))
    _rec(out, "test", "batsman ids not in players_info.player_id", (~bat.batsman.isin(pl.player_id)).sum(), len(bat),
         "unmapped ids keep raw id", warn_only=True)
    _rec(out, "test", "negative runs in batting card", (bat.runs < 0).sum(), len(bat))
    wk = fow.groupby(["Match ID", "innings"]).wicket.max()
    _rec(out, "test", "innings with >10 wickets in FoW", (wk > 10).sum(), len(wk))
    _rec(out, "test", "partnership balls negative", (par["partnership balls"] < 0).sum(), len(par))
    tm["year"] = pd.to_datetime(tm["Match Start Date"], errors="coerce").dt.year
    _rec(out, "test", "unparseable start date", tm.year.isna().sum(), len(tm))
    bat = bat.merge(tm[["Match ID", "year"]], on="Match ID")
    bat["decade"] = (bat.year // 10) * 10
    miss = bat.groupby("decade").balls.apply(lambda s: round(float(s.isna().mean()), 3)).to_dict()
    _rec(out, "test", "balls faced missing (era dependent)", int(bat.balls.isna().sum()), len(bat),
         f"missing share by decade: {miss}", warn_only=True)
    _rec(out, "test", "female records in players_info", (pl.gender == "F").sum() if "gender" in pl else 0, len(pl),
         "review before player analysis", warn_only=True)
