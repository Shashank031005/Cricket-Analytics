import numpy as np
import pandas as pd

from config.settings import get_settings

DS_FORMAT = {"ipl": "T20", "t20_wc": "T20", "t20i": "T20", "odi": "ODI", "odi_wc": "ODI"}
BOWLER_CREDIT = {"bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket"}
PHASES = {"T20": [(1, 6, "powerplay"), (7, 15, "middle"), (16, 20, "death")],
          "ODI": [(1, 10, "powerplay"), (11, 40, "middle"), (41, 50, "death")]}
PROC = get_settings().processed_dir


def load_deliveries(ds):
    return pd.read_pickle(PROC / f"deliveries_{ds}.pkl.gz")


def add_phase(d, ds):
    fmt = DS_FORMAT[ds]
    over = d["over"].astype(int)
    phase = np.full(len(d), "other", dtype=object)
    for lo, hi, name in PHASES[fmt]:
        phase[(over >= lo) & (over <= hi)] = name
    d["phase"] = pd.Categorical(phase, categories=["powerplay", "middle", "death", "other"])
    return d


def regular(d):
    return d[~d.is_super_over.astype(bool)]


def batter_innings(d):
    d = d.copy()
    legal = d["legal"].astype("boolean").fillna(d["runs_extras"] == 0).astype(bool)
    d["_legal"] = legal
    d["_four"], d["_six"] = d.runs_batter == 4, d.runs_batter == 6
    d["_dot"] = legal & (d.runs_total == 0)
    d["_out"] = d.is_wicket & (d.player_out == d.batter)
    g = d.groupby(["uid", "innings", "batter"], observed=True)
    out = g.agg(dataset=("dataset", "first"), date=("date", "first"), team=("batting_team", "first"),
                runs=("runs_batter", "sum"), balls=("_legal", "sum"), fours=("_four", "sum"),
                sixes=("_six", "sum"), dots=("_dot", "sum"), out=("_out", "max"),
                first_over=("over", "min")).reset_index()
    out["team"] = out["team"].astype(str)
    out["strike_rate"] = np.where(out.balls > 0, out.runs / out.balls * 100, np.nan)
    return out


def bowler_innings(d):
    d = d.copy()
    legal = d["legal"].astype("boolean").fillna(d["runs_extras"] == 0).astype(bool)
    d["_legal"] = legal
    d["_wkt"] = d.is_wicket & d.wicket_kind.isin(BOWLER_CREDIT)
    d["_dot"] = legal & (d.runs_total == 0)
    d["_bound"] = d.runs_batter.isin([4, 6])
    g = d.groupby(["uid", "innings", "bowler"], observed=True)
    out = g.agg(dataset=("dataset", "first"), date=("date", "first"), team=("bowling_team", "first"),
                balls=("_legal", "sum"), runs=("runs_total", "sum"), wickets=("_wkt", "sum"),
                dots=("_dot", "sum"), boundaries=("_bound", "sum")).reset_index()
    out["team"] = out["team"].astype(str)
    out["economy"] = np.where(out.balls > 0, out.runs / out.balls * 6, np.nan)
    return out


def over_table(d):
    g = d.groupby(["uid", "innings", "over"], observed=True)
    return g.agg(dataset=("dataset", "first"), runs=("runs_total", "sum"), wickets=("is_wicket", "sum"),
                 balls=("runs_total", "size")).reset_index()


def build_all():
    out = get_settings().features_dir
    out.mkdir(parents=True, exist_ok=True)
    bats, bowls = [], []
    for ds in DS_FORMAT:
        d = regular(load_deliveries(ds))
        bats.append(batter_innings(d))
        bowls.append(bowler_innings(d))
    pd.concat(bats, ignore_index=True).to_pickle(out / "batter_innings.pkl.gz")
    pd.concat(bowls, ignore_index=True).to_pickle(out / "bowler_innings.pkl.gz")
    return out
