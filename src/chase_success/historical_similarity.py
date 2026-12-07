import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from config.settings import get_settings
from src.chase_success import snapshot_builder as SB

S = get_settings()
SIM_FEATURES = ["target", "runs_remaining", "balls_remaining", "wickets_remaining", "rrr", "crr"]
WEIGHTS = np.array([0.5, 1.0, 1.0, 1.5, 1.0, 0.5])
_CACHE = {}


def _index(ds):
    if ds not in _CACHE:
        st = SB.load_states(ds)
        st = st[st.balls_elapsed % 3 == 0] if len(st) > 300000 else st
        X = st[SIM_FEATURES].to_numpy(float)
        X[:, SIM_FEATURES.index("rrr")] = np.minimum(X[:, SIM_FEATURES.index("rrr")], 30.0)
        mu, sd = X.mean(0), X.std(0)
        Z = (X - mu) / sd * WEIGHTS
        matches = pd.read_pickle(S.processed_dir / "matches.pkl.gz").set_index("uid")
        _CACHE[ds] = (st.reset_index(drop=True), NearestNeighbors(n_neighbors=60).fit(Z), mu, sd, matches)
    return _CACHE[ds]


def similar(ds, state, k=5, pool=200):
    st, nn, mu, sd, matches = _index(ds)
    q = np.array([[state[f] for f in SIM_FEATURES]], float)
    q[0, SIM_FEATURES.index("rrr")] = min(q[0, SIM_FEATURES.index("rrr")], 30.0)
    dist, idx = nn.kneighbors((q - mu) / sd * WEIGHTS, n_neighbors=min(pool, len(st)))
    seen, rows = set(), []
    for d, i in zip(dist[0], idx[0]):
        r = st.iloc[i]
        if r.uid in seen:
            continue
        seen.add(r.uid)
        m = matches.loc[r.uid]
        rows.append({"match_id": r.uid, "date": str(m.date.date()) if pd.notna(m.date) else None, "chasing_team": r.chasing_team,
                     "opponent": r.bowling_team, "venue": str(m.venue_raw).split("|")[0], "format": SB.FORMAT_LABEL[ds],
                     "target": int(r.target), "runs_scored": int(r.runs_scored), "wickets_lost": int(r.wickets_lost),
                     "balls_elapsed": int(r.balls_elapsed), "required_rate": round(float(r.rrr), 2), "distance": round(float(d), 3),
                     "result": "chase successful" if r.chase_success == 1 else "chase failed",
                     "final_chase_score": None if pd.isna(m.inn2_runs) else int(m.inn2_runs)})
    top = rows[:k]
    pool_rows = rows[:50]
    rate = float(np.mean([x["result"] == "chase successful" for x in pool_rows])) if pool_rows else None
    return {"matches": top, "neighbourhood_success_rate": None if rate is None else round(rate, 3), "neighbourhood_size": len(pool_rows)}
