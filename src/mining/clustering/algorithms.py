import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors


def _pp_init(X, k, rng):
    centers = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        centers.append(X[rng.choice(len(X), p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(len(X))])
    return np.array(centers)


def kmeans(X, k, seed=42, n_init=5, iters=100):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        c = _pp_init(X, k, rng)
        for _ in range(iters):
            lab = ((X[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
            new = np.array([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        inertia = ((X - c[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, lab, c)
    return best[1], {"inertia": float(best[0])}


def kmedoids(X, k, seed=42, iters=50):
    rng = np.random.default_rng(seed)
    D = np.sqrt(((X[:, None, :] - X[None]) ** 2).sum(-1))
    med = [int(rng.integers(len(X)))]
    for _ in range(k - 1):
        med.append(int(D[:, med].min(1).argmax()))
    med = np.array(med)
    for _ in range(iters):
        lab = D[:, med].argmin(1)
        new = np.array([np.where(lab == j)[0][D[np.ix_(lab == j, lab == j)].sum(0).argmin()] if (lab == j).any() else med[j]
                        for j in range(k)])
        if set(new) == set(med):
            break
        med = new
    lab = D[:, med].argmin(1)
    return lab, {"cost": float(D[np.arange(len(X)), med[lab]].sum()), "medoid_index": med.tolist()}


def agglomerative(X, k, method="average"):
    Z = linkage(X, method=method)
    return fcluster(Z, k, criterion="maxclust") - 1, {"linkage": method}


def divisive(X, k, seed=42):
    clusters = [np.arange(len(X))]
    while len(clusters) < k:
        sse = [((X[c] - X[c].mean(0)) ** 2).sum() if len(c) > 1 else 0 for c in clusters]
        target = clusters.pop(int(np.argmax(sse)))
        lab, _ = kmeans(X[target], 2, seed, n_init=3)
        clusters += [target[lab == 0], target[lab == 1]]
    out = np.zeros(len(X), int)
    for i, c in enumerate(clusters):
        out[c] = i
    return out, {"method": "bisecting k-means"}


def dbscan(X, eps, min_samples=5):
    nn = NearestNeighbors(radius=eps).fit(X)
    neigh = nn.radius_neighbors(X, return_distance=False)
    core = np.array([len(n) >= min_samples for n in neigh])
    lab = np.full(len(X), -1)
    cid = 0
    for i in range(len(X)):
        if lab[i] != -1 or not core[i]:
            continue
        lab[i] = cid
        stack = [i]
        while stack:
            p = stack.pop()
            if not core[p]:
                continue
            for q in neigh[p]:
                if lab[q] == -1:
                    lab[q] = cid
                    stack.append(q)
        cid += 1
    return lab, {"eps": float(eps), "min_samples": min_samples}


def suggest_eps(X, min_samples=5, q=0.9):
    d = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)[0][:, -1]
    return float(np.quantile(d, q))


def grid_cluster(X, cells=8, min_density=None):
    Z = PCA(n_components=min(3, X.shape[1])).fit_transform(X)
    lo, hi = Z.min(0), Z.max(0)
    idx = np.clip(((Z - lo) / (hi - lo + 1e-12) * cells).astype(int), 0, cells - 1)
    keys = [tuple(r) for r in idx]
    counts = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    thr = min_density or max(3, 0.5 * np.mean(list(counts.values())))
    dense = {k for k, v in counts.items() if v >= thr}
    comp, cid = {}, 0
    for start in dense:
        if start in comp:
            continue
        comp[start] = cid
        stack = [start]
        while stack:
            cur = stack.pop()
            for d in range(len(cur)):
                for s in (-1, 1):
                    nb = cur[:d] + (cur[d] + s,) + cur[d + 1:]
                    if nb in dense and nb not in comp:
                        comp[nb] = cid
                        stack.append(nb)
        cid += 1
    lab = np.array([comp.get(k, -1) for k in keys])
    return lab, {"cells_per_dim": cells, "density_threshold": float(thr), "dense_cells": len(dense)}


def gmm_em(X, k, seed=42, iters=150):
    n, d = X.shape
    lab, _ = kmeans(X, k, seed, n_init=3)
    mu = np.array([X[lab == j].mean(0) for j in range(k)])
    var = np.array([X[lab == j].var(0) + 1e-3 for j in range(k)])
    pi = np.array([(lab == j).mean() for j in range(k)])
    prev = -np.inf
    for _ in range(iters):
        logp = np.stack([-0.5 * (np.log(2 * np.pi * var[j]) + (X - mu[j]) ** 2 / var[j]).sum(1) + np.log(pi[j]) for j in range(k)], 1)
        m = logp.max(1, keepdims=True)
        ll = float((m[:, 0] + np.log(np.exp(logp - m).sum(1))).sum())
        r = np.exp(logp - m)
        r /= r.sum(1, keepdims=True)
        nk = r.sum(0) + 1e-9
        pi, mu = nk / n, (r.T @ X) / nk[:, None]
        var = np.stack([(r[:, j:j + 1] * (X - mu[j]) ** 2).sum(0) / nk[j] + 1e-3 for j in range(k)])
        if abs(ll - prev) < 1e-5 * abs(ll):
            break
        prev = ll
    params = k * (2 * d + 1) - 1
    return r.argmax(1), {"log_likelihood": ll, "bic": float(-2 * ll + params * np.log(n))}


def evaluate(X, labels, sample=3000, seed=42):
    mask = labels >= 0
    out = {"clusters": int(len(set(labels[mask]))), "noise_pct": round(float((~mask).mean() * 100), 2),
           "sizes": {int(c): int((labels == c).sum()) for c in sorted(set(labels)) if c >= 0}}
    if out["clusters"] < 2 or mask.sum() < 10:
        return out | {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    Xm, lm = X[mask], labels[mask]
    if len(Xm) > sample:
        idx = np.random.default_rng(seed).choice(len(Xm), sample, replace=False)
        sil = silhouette_score(Xm[idx], lm[idx]) if len(set(lm[idx])) > 1 else None
    else:
        sil = silhouette_score(Xm, lm)
    return out | {"silhouette": None if sil is None else round(float(sil), 4),
                  "davies_bouldin": round(float(davies_bouldin_score(Xm, lm)), 4),
                  "calinski_harabasz": round(float(calinski_harabasz_score(Xm, lm)), 2)}
