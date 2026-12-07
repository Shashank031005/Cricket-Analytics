import numpy as np
import pandas as pd

from config.settings import get_settings

S = get_settings()
XI = 11
WEIGHTS = {"batting": 1.0, "bowling": 1.0, "depth": 0.3, "size_penalty": 2.0, "bowler_penalty": 1.5, "batter_penalty": 1.0}
MIN_BOWLERS, MIN_BATTERS = 5, 5


def build_pool(size=48, since=2021):
    bi = pd.read_pickle(S.features_dir / "batter_innings.pkl.gz")
    bo = pd.read_pickle(S.features_dir / "bowler_innings.pkl.gz")
    bi = bi[(bi.dataset == "ipl") & (pd.to_datetime(bi.date).dt.year >= since)]
    bo = bo[(bo.dataset == "ipl") & (pd.to_datetime(bo.date).dt.year >= since)]
    bat = bi.groupby("batter").agg(innings=("runs", "size"), runs=("runs", "sum"), balls=("balls", "sum"))
    bowl = bo.groupby("bowler").agg(b_innings=("balls", "size"), b_balls=("balls", "sum"), b_runs=("runs", "sum"), wickets=("wickets", "sum"))
    pool = bat.join(bowl, how="outer").fillna(0)
    pool["involvement"] = pool.balls + pool.b_balls
    pool = pool[(pool.balls >= 150) | (pool.b_balls >= 150)].nlargest(size, "involvement").copy()
    pool["bat_impact"] = np.where(pool.innings >= 10, pool.runs / pool.innings.clip(lower=1) * (pool.runs / pool.balls.clip(lower=1)), 0)
    pool["bowl_impact"] = np.where(pool.b_innings >= 10,
                                   pool.wickets / pool.b_innings.clip(lower=1) * (8.5 / (pool.b_runs / pool.b_balls.clip(lower=1) * 6).clip(lower=4)), 0)
    pool["bat"] = pool.bat_impact.rank(pct=True) * (pool.bat_impact > 0)
    pool["bowl"] = pool.bowl_impact.rank(pct=True) * (pool.bowl_impact > 0)
    pool["is_batter"] = (pool.innings >= 10).astype(int)
    pool["is_bowler"] = ((pool.b_balls / pool.b_innings.clip(lower=1) >= 6) & (pool.b_innings >= 10)).astype(int)
    pool.index.name = "player"
    return pool.reset_index()


def make_fitness(pool, weights=WEIGHTS):
    bat, bowl = pool.bat.to_numpy(), pool.bowl.to_numpy()
    isb, isw = pool.is_batter.to_numpy(), pool.is_bowler.to_numpy()

    def fitness(c):
        sel = np.asarray(c, bool)
        n = int(sel.sum())
        if n == 0:
            return 1e-3
        top_bat = np.sort(bat[sel])[::-1]
        top_bowl = np.sort(bowl[sel])[::-1]
        value = weights["batting"] * top_bat[:6].sum() + weights["bowling"] * top_bowl[:5].sum()
        value += weights["depth"] * (top_bat[6:].sum() if n > 6 else 0)
        penalty = weights["size_penalty"] * abs(n - XI)
        penalty += weights["bowler_penalty"] * max(0, MIN_BOWLERS - int((isw[sel]).sum()))
        penalty += weights["batter_penalty"] * max(0, MIN_BATTERS - int((isb[sel]).sum()))
        return max(1e-3, value - penalty + 0.5)

    return fitness


def greedy_xi(pool, fitness):
    score = (pool.bat + pool.bowl).to_numpy()
    c = np.zeros(len(pool), np.int8)
    c[np.argsort(score)[::-1][:XI]] = 1
    return c, fitness(c)


def decode_top_k(vec):
    c = np.zeros(len(vec), np.int8)
    c[np.argsort(vec)[::-1][:XI]] = 1
    return c
