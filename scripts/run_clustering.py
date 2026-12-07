import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from config.settings import get_settings
from src.feature_engineering import cluster_features as F
from src.mining.clustering import algorithms as A
from src.utils.logging import get_logger

log = get_logger("clustering")
S = get_settings()
OUT = S.experiments_dir / "clustering"
SEED = S.random_seed


def zscore(df):
    z = (df - df.mean()) / df.std().replace(0, 1)
    return z.clip(-5, 5)


def stability(X, fn, runs=8):
    rng = np.random.default_rng(SEED)
    ref = fn(X)
    scores = []
    for _ in range(runs):
        idx = np.sort(rng.choice(len(X), int(len(X) * 0.8), replace=False))
        sub = fn(X[idx])
        scores.append(adjusted_rand_score(ref[idx], sub))
    return round(float(np.mean(scores)), 4)


def run_entity(name, df):
    X = zscore(df).to_numpy()
    n = len(X)
    res = {"entity": name, "rows": n, "features": list(df.columns)}
    sel = []
    for k in range(2, 9):
        lab, info = A.kmeans(X, k, SEED, n_init=4)
        ev = A.evaluate(X, lab)
        sel.append({"k": k, "inertia": round(info["inertia"], 1), "silhouette": ev["silhouette"],
                    "davies_bouldin": ev["davies_bouldin"], "calinski_harabasz": ev["calinski_harabasz"]})
    res["k_selection"] = sel
    k = max((s for s in sel if 3 <= s["k"] <= 7), key=lambda s: s["silhouette"])["k"]
    res["chosen_k"] = k
    cap = min(n, 1800)
    sub = np.random.default_rng(SEED).choice(n, cap, replace=False) if n > cap else np.arange(n)
    Xs = X[sub]
    algos = {}
    runs = {
        "kmeans": lambda: A.kmeans(X, k, SEED),
        "kmedoids": lambda: A.kmedoids(Xs, k, SEED),
        "hierarchical_ward": lambda: A.agglomerative(Xs, k, "ward"),
        "hierarchical_single": lambda: A.agglomerative(Xs, k, "single"),
        "hierarchical_complete": lambda: A.agglomerative(Xs, k, "complete"),
        "hierarchical_average": lambda: A.agglomerative(Xs, k, "average"),
        "hierarchical_centroid": lambda: A.agglomerative(Xs, k, "centroid"),
        "divisive_bisecting_kmeans": lambda: A.divisive(Xs, k, SEED),
        "dbscan": lambda: A.dbscan(Xs, A.suggest_eps(Xs, 5, 0.9), 5),
        "grid_based": lambda: A.grid_cluster(X, 8),
        "gmm_em_diag_own": lambda: A.gmm_em(X, k, SEED),
    }
    labels = {}
    for aname, fn in runs.items():
        lab, info = fn()
        data = Xs if aname not in ("kmeans", "grid_based", "gmm_em_diag_own") else X
        algos[aname] = A.evaluate(data, lab) | {"params": info, "points": int(len(data))}
        labels[aname] = lab
    gm = GaussianMixture(k, covariance_type="full", random_state=SEED, n_init=2).fit(X)
    glab = gm.predict(X)
    algos["gmm_sklearn_full"] = A.evaluate(X, glab) | {"params": {"bic": round(float(gm.bic(X)), 1)}, "points": n}
    algos["kmeans"]["stability_ari"] = stability(X, lambda Z: A.kmeans(Z, k, SEED, n_init=2)[0])
    algos["hierarchical_ward"]["stability_ari"] = stability(Xs, lambda Z: A.agglomerative(Z, k, "ward")[0])
    algos["gmm_em_diag_own"]["stability_ari"] = stability(X, lambda Z: A.gmm_em(Z, k, SEED)[0])
    res["algorithms"] = algos
    lab = labels["kmeans"]
    prof = df.assign(cluster=lab).groupby("cluster").mean().round(3)
    z = (prof - df.mean()) / df.std().replace(0, 1)
    cent = np.array([X[lab == j].mean(0) for j in range(k)])
    reps = {int(j): df.index[np.argsort(((X - cent[j]) ** 2).sum(1) + np.where(lab == j, 0, 1e9))[:4]].tolist() for j in range(k)}
    res["profiles"] = {"raw_means": prof.reset_index().to_dict("records"), "z_means": z.round(2).reset_index().to_dict("records"),
                       "sizes": {int(j): int((lab == j).sum()) for j in range(k)}, "representatives": reps}
    pca = PCA(2).fit(X)
    pts = np.random.default_rng(SEED).choice(n, min(1500, n), replace=False)
    xy = pca.transform(X[pts])
    res["pca"] = {"explained": pca.explained_variance_ratio_.round(3).tolist(),
                  "points": [[round(float(a), 3), round(float(b), 3), int(lab[i]), df.index[i]] for (a, b), i in zip(xy, pts)]}
    ds = np.random.default_rng(SEED).choice(n, min(60, n), replace=False)
    d = dendrogram(linkage(X[ds], "ward"), no_plot=True, labels=[str(df.index[i]) for i in ds])
    res["dendrogram"] = {"icoord": d["icoord"], "dcoord": d["dcoord"], "leaves": d["ivl"]}
    return res


def main():
    sets = {"batters_ipl": F.batter_entities("ipl", 300), "batters_t20i": F.batter_entities("t20i", 200),
            "batters_odi": F.batter_entities("odi", 1000), "bowlers_ipl": F.bowler_entities("ipl", 300),
            "bowlers_t20i": F.bowler_entities("t20i", 200), "bowlers_odi": F.bowler_entities("odi", 600),
            "teams_ipl_seasons": F.team_entities(), "innings_ipl": F.innings_entities("ipl"),
            "chase_states_ipl": F.chase_state_entities("ipl")}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in sets.items():
        r = run_entity(name, df)
        (OUT / f"{name}.json").write_text(json.dumps(r, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
        a = r["algorithms"]
        print(f"\n== {name} n={r['rows']} k={r['chosen_k']}")
        print(pd.DataFrame({m: {c: v.get(c) for c in ("clusters", "noise_pct", "silhouette", "davies_bouldin", "calinski_harabasz", "stability_ari")} for m, v in a.items()}).T.to_string())
        print("sizes", r["profiles"]["sizes"], "| reps", {k: v[:2] for k, v in r["profiles"]["representatives"].items()})


if __name__ == "__main__":
    main()
