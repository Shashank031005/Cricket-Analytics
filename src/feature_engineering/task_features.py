import numpy as np
import pandas as pd

from config.settings import get_settings
from src.analytics.tables import DS_FORMAT, load_deliveries, regular
from src.ingestion import registry_loader as R

S = get_settings()
CHECKPOINTS = {"T20": (6, 10, 15), "ODI": (10, 20, 30, 40)}


def _matches():
    return pd.read_pickle(S.processed_dir / "matches.pkl.gz")


def _prior_mean(df, key, value, min_n=1):
    g = df.groupby(key, dropna=True)[value]
    prior = g.transform(lambda s: s.shift(1).expanding().mean())
    return prior


def first_innings_states(ds, over):
    d = regular(load_deliveries(ds))
    d1 = d[(d.innings == 1)]
    sub = d1[d1.over <= over].assign(_b=lambda x: x.runs_batter.isin([4, 6]), _z=lambda x: x.runs_total == 0)
    last3 = sub[sub.over > over - 3].groupby("uid", observed=True).runs_total.sum().rename("runs_last3")
    g = sub.groupby("uid", observed=True).agg(runs=("runs_total", "sum"), wickets=("is_wicket", "sum"),
                                               boundaries=("_b", "sum"), dots=("_z", "sum"), balls=("runs_total", "size"),
                                               team=("batting_team", "first"), opp=("bowling_team", "first"),
                                               date=("date", "first"))
    g = g.join(last3)
    inn = pd.read_pickle(S.processed_dir / "innings.pkl.gz")
    final = inn[(inn.innings == 1) & (inn.dataset == ds)].set_index("uid").runs
    m = _matches().set_index("uid")
    g["final_total"] = final.reindex(g.index)
    g["venue_id"] = m.venue_id.reindex(g.index)
    g["team"], g["opp"] = g.team.astype(str), g.opp.astype(str)
    g = g.dropna(subset=["final_total"]).sort_values("date").reset_index()
    g["run_rate"] = g.runs / g.over_balls if "over_balls" in g else g.runs / over * 1.0
    g["boundary_share"] = g.boundaries / g.balls
    g["dot_share"] = g.dots / g.balls
    g["team_prior_mean"] = _prior_mean(g, "team", "final_total")
    g["venue_prior_mean"] = _prior_mean(g, "venue_id", "final_total")
    gm = g.final_total.expanding().mean().shift(1)
    g["team_prior_mean"] = g.team_prior_mean.fillna(gm)
    g["venue_prior_mean"] = g.venue_prior_mean.fillna(gm)
    g["checkpoint_over"], g["dataset"] = over, ds
    g["season"] = pd.to_datetime(g.date).dt.year
    return g.dropna(subset=["team_prior_mean"]).reset_index(drop=True)


FIRST_INN_FEATURES = ["runs", "wickets", "run_rate", "boundary_share", "dot_share", "runs_last3",
                      "team_prior_mean", "venue_prior_mean"]


def next_ball_wicket(ds="ipl"):
    d = regular(load_deliveries(ds)).reset_index(drop=True)
    m = _matches().set_index("uid")
    gk = ["uid", "innings"]
    g = d.groupby(gk, observed=True)
    d["runs_before"] = g.runs_total.cumsum() - d.runs_total
    d["wickets_before"] = g.is_wicket.cumsum().astype(int) - d.is_wicket.astype(int)
    d["balls_before"] = g.cumcount()
    d["runs_last12"] = g.runs_total.transform(lambda s: s.shift(1).rolling(12, min_periods=1).sum()).fillna(0)
    d["wkts_last12"] = g.is_wicket.transform(lambda s: s.astype(int).shift(1).rolling(12, min_periods=1).sum()).fillna(0)
    d["batter_balls_before"] = d.groupby(gk + ["batter"], observed=True).cumcount()
    d["bowler_balls_before"] = d.groupby(gk + ["bowler"], observed=True).cumcount()
    d["batter_runs_before"] = d.groupby(gk + ["batter"], observed=True).runs_batter.cumsum() - d.runs_batter
    d["crr_before"] = np.where(d.balls_before > 0, d.runs_before / d.balls_before * 6, 0.0)
    tgt = d.uid.map(dict(zip(m.index, m.target))).astype(float)
    d["is_chase"] = (d.innings == 2).astype(int)
    rem = tgt - d.runs_before
    d["rrr_before"] = np.where((d.innings == 2) & (d.balls_before < 120), rem / ((120 - d.balls_before).clip(lower=1) / 6), 0.0)
    d["rrr_before"] = d.rrr_before.clip(-5, 40)
    d["label"] = d.is_wicket.astype(int)
    d["season"] = pd.to_datetime(d.date).dt.year
    d["match_date"] = pd.to_datetime(d.date)
    feats = ["over", "balls_before", "wickets_before", "runs_before", "crr_before", "runs_last12", "wkts_last12",
             "batter_balls_before", "batter_runs_before", "bowler_balls_before", "is_chase", "rrr_before"]
    return d[["uid", "match_date", "season"] + feats + ["label"]], feats


def batter_form(ds="ipl", min_prior=5):
    bi = pd.read_pickle(S.features_dir / "batter_innings.pkl.gz")
    bi = bi[(bi.dataset == ds) & (bi.balls > 0)].sort_values(["batter", "date", "uid"]).reset_index(drop=True)
    g = bi.groupby("batter")
    bi["prior_innings"] = g.cumcount()
    for k in (5, 10):
        bi[f"prior_avg_{k}"] = g.runs.transform(lambda s: s.shift(1).rolling(k, min_periods=3).mean())
    bi["prior_sr"] = g.apply(lambda x: (x.runs.shift(1).expanding().sum() / x.balls.shift(1).expanding().sum() * 100)
                              ).reset_index(level=0, drop=True)
    bi["prior_boundary_rate"] = g.apply(lambda x: ((x.fours + x.sixes).shift(1).expanding().sum() /
                                                    x.balls.shift(1).expanding().sum())).reset_index(level=0, drop=True)
    bi["opener"] = (bi.first_over <= 1).astype(int)
    bi["position_bucket"] = pd.cut(bi.first_over, [0, 1, 6, 15, 60], labels=[0, 1, 2, 3]).astype(float)
    bi["chasing"] = (bi.innings == 2).astype(int)
    bi = bi[bi.prior_innings >= min_prior].dropna(subset=["prior_avg_5", "prior_avg_10", "prior_sr"])
    bi["label30"] = (bi.runs >= 30).astype(int)
    bi["season"] = pd.to_datetime(bi.date).dt.year
    feats = ["prior_innings", "prior_avg_5", "prior_avg_10", "prior_sr", "prior_boundary_rate", "position_bucket", "chasing"]
    return bi.reset_index(drop=True), feats


def ipl_match_outcome():
    m = _matches()
    m = m[(m.dataset == "ipl") & m.chase_valid].sort_values("date").reset_index(drop=True)
    rows, history, h2h, venue = [], {}, {}, {}
    for r in m.itertuples():
        bf, ch = r.inn1_team, r.inn2_team
        hist = lambda t: history.get(t, [])[-20:]
        wbf, wch = hist(bf), hist(ch)
        pair = h2h.get((bf, ch), [])
        vh = venue.get(r.venue_id, []) if r.venue_id else []
        rows.append({"uid": r.uid, "date": r.date, "season": r.season,
                     "bf_win_rate": np.mean(wbf) if len(wbf) >= 5 else np.nan,
                     "ch_win_rate": np.mean(wch) if len(wch) >= 5 else np.nan,
                     "h2h_bf_rate": np.mean(pair) if len(pair) >= 3 else np.nan,
                     "venue_bf_win_rate": np.mean(vh) if len(vh) >= 5 else np.nan,
                     "toss_winner_bats_first": int(r.toss_winner == bf),
                     "toss_decision_bat": int(r.toss_decision == "bat"),
                     "label": int(r.winner == bf)})
        bf_won = int(r.winner == bf)
        history.setdefault(bf, []).append(bf_won)
        history.setdefault(ch, []).append(1 - bf_won)
        h2h.setdefault((bf, ch), []).append(bf_won)
        h2h.setdefault((ch, bf), []).append(1 - bf_won)
        if r.venue_id:
            venue.setdefault(r.venue_id, []).append(bf_won)
    out = pd.DataFrame(rows)
    feats = ["bf_win_rate", "ch_win_rate", "h2h_bf_rate", "venue_bf_win_rate", "toss_winner_bats_first", "toss_decision_bat"]
    out[feats] = out[feats].fillna(out[feats].mean())
    return out, feats


def test_draw():
    tm = R.load("test", "matches").df
    tm["date"] = pd.to_datetime(tm["Match Start Date"], errors="coerce")
    tm["draw"] = (tm["Match Winner"].isna() & ~tm["Match Result Text"].str.contains("tied", na=False)).astype(int)
    a = tm["Innings1 Team1 Runs Scored"]
    b = tm["Innings1 Team2 Runs Scored"]
    toss_bat = (tm["Toss Winner Choice"] == "bat").astype(int)
    out = pd.DataFrame({"uid": tm["Match ID"], "date": tm.date, "year": tm.date.dt.year, "team1_inn1": a, "team2_inn1": b,
                        "first_innings_total_sum": a + b, "first_innings_lead_abs": (a - b).abs(),
                        "toss_bat": toss_bat, "label": tm.draw}).dropna()
    return out.sort_values("date").reset_index(drop=True), ["year", "team1_inn1", "team2_inn1", "first_innings_total_sum",
                                                             "first_innings_lead_abs", "toss_bat"]
