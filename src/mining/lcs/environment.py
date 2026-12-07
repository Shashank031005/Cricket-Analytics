import numpy as np
import pandas as pd

from config.settings import get_settings

S = get_settings()
ACTIONS = ["Aggressive", "Accumulate", "PreserveWickets", "HighRisk"]
BITS = 8
RRR_CUTS, WKT_CUTS, GAP_CUTS = (6, 9, 12), (3, 6), (-1.5, 1.5)
PHASE_CODE = {"powerplay": 0, "middle": 1, "death": 2}


def encode(rrr, wickets_remaining, phase, rr_diff):
    a = int(np.searchsorted(RRR_CUTS, rrr, side="right"))
    b = int(np.searchsorted(WKT_CUTS, wickets_remaining, side="left"))
    c = PHASE_CODE[phase]
    d = int(np.searchsorted(GAP_CUTS, rr_diff, side="right"))
    return f"{a:02b}{b:02b}{c:02b}{d:02b}"


def behavior(runs, wickets):
    if wickets >= 1:
        return 3
    if runs >= 10:
        return 0
    if runs <= 5:
        return 2
    return 1


def transitions(ds="ipl"):
    st = pd.read_pickle(S.features_dir / f"chase_states_{ds}.pkl.gz")
    st = st[st.balls_elapsed % 6 == 0].sort_values(["uid", "balls_elapsed"]).copy()
    g = st.groupby("uid")
    st["next_runs"] = g.runs_scored.shift(-1) - st.runs_scored
    st["next_wkts"] = g.wickets_lost.shift(-1) - st.wickets_lost
    st["next_balls"] = g.balls_elapsed.shift(-1) - st.balls_elapsed
    st = st[(st.next_balls == 6)].copy()
    st["state"] = [encode(r, w, p, d) for r, w, p, d in zip(st.rrr, st.wickets_remaining, st.phase, st.rr_diff)]
    st["behavior"] = [behavior(r, w) for r, w in zip(st.next_runs, st.next_wkts)]
    return st[["uid", "match_date", "balls_elapsed", "state", "behavior", "chase_success", "rrr", "wickets_remaining", "phase", "rr_diff"]].reset_index(drop=True)


class RewardTable:
    def __init__(self, tr, min_n=5, scale=1000.0):
        g = tr.groupby(["state", "behavior"]).chase_success.agg(["sum", "count"])
        self.n = {k: int(v) for k, v in g["count"].items()}
        self.p = {k: (s + 1) / (c + 2) for k, s, c in zip(g.index, g["sum"], g["count"]) if c >= min_n}
        self.scale = scale
        self.states = sorted({k[0] for k in self.p})

    def reward(self, state, action):
        return self.scale * self.p.get((state, action), 0.0)

    def best(self, state):
        vals = [self.p.get((state, a), 0.0) for a in range(4)]
        return int(np.argmax(vals)), max(vals)

    def supported(self, state, action):
        return (state, action) in self.p


def split_chases(tr, frac=0.8):
    order = tr.groupby("uid").match_date.min().sort_values().index
    cut = int(len(order) * frac)
    train, test = set(order[:cut]), set(order[cut:])
    return tr[tr.uid.isin(train)].reset_index(drop=True), tr[tr.uid.isin(test)].reset_index(drop=True)


def episodes(tr):
    return [g.sort_values("balls_elapsed").state.tolist() for _, g in tr.groupby("uid")]


def evaluate_policy(policy, test_table, states):
    rows = []
    counts = states if isinstance(states, dict) else {k: v for k, v in zip(*np.unique(states, return_counts=True))}
    for s, w in counts.items():
        a = policy(s)
        best_a, best_p = test_table.best(s)
        if best_p == 0.0 or not test_table.supported(s, a):
            continue
        rows.extend([(test_table.p[(s, a)], best_p)] * int(w))
    if not rows:
        return {"mean_reward": None, "optimal": None, "ratio": None, "states": 0}
    r = np.array(rows)
    return {"mean_reward": float(r[:, 0].mean() * 1000), "optimal": float(r[:, 1].mean() * 1000),
            "ratio": float(r[:, 0].mean() / r[:, 1].mean()), "states": int(len(rows))}
