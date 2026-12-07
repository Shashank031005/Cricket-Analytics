import numpy as np


def _impurity(pos, n, criterion):
    p = pos / np.maximum(n, 1)
    if criterion == "gini":
        return 2 * p * (1 - p)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return np.nan_to_num(h)


class DecisionTree:
    def __init__(self, criterion="gini", max_depth=6, min_samples_leaf=30, n_candidates=16):
        if criterion not in ("gini", "info_gain", "gain_ratio"):
            raise ValueError(criterion)
        self.criterion, self.max_depth = criterion, max_depth
        self.min_leaf, self.n_candidates = min_samples_leaf, n_candidates

    def _split(self, X, y, idx):
        n, pos_total = len(idx), y[idx].sum()
        imp = "gini" if self.criterion == "gini" else "entropy"
        parent = _impurity(np.array(pos_total), np.array(n), imp)
        best = (0.0, None, None)
        for f in range(X.shape[1]):
            x = X[idx, f]
            order = np.argsort(x, kind="stable")
            xs, ys = x[order], y[idx][order]
            cum = np.cumsum(ys)
            cuts = np.unique(np.linspace(self.min_leaf, n - self.min_leaf, self.n_candidates).astype(int))
            cuts = cuts[(cuts > 0) & (cuts < n)]
            if len(cuts) == 0:
                continue
            valid = xs[cuts - 1] < xs[cuts]
            cuts = cuts[valid]
            if len(cuts) == 0:
                continue
            nl, pl = cuts, cum[cuts - 1]
            nr, pr = n - nl, pos_total - pl
            child = (nl * _impurity(pl, nl, imp) + nr * _impurity(pr, nr, imp)) / n
            gain = parent - child
            if self.criterion == "gain_ratio":
                fl = nl / n
                si = -(fl * np.log2(fl) + (1 - fl) * np.log2(1 - fl))
                gain = gain / np.maximum(si, 1e-9)
            k = int(np.argmax(gain))
            if gain[k] > best[0]:
                best = (float(gain[k]), f, float((xs[cuts[k] - 1] + xs[cuts[k]]) / 2))
        return best

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        self.n_features_ = X.shape[1]
        self.importance_ = np.zeros(X.shape[1])
        self.nodes = []

        def build(idx, depth):
            node_id = len(self.nodes)
            pos, n = int(y[idx].sum()), len(idx)
            self.nodes.append({"leaf": True, "p": (pos + 1) / (n + 2), "n": n})
            if depth >= self.max_depth or n < 2 * self.min_leaf or pos in (0, n):
                return node_id
            gain, f, thr = self._split(X, y, idx)
            if f is None:
                return node_id
            self.importance_[f] += gain * n
            mask = X[idx, f] <= thr
            self.nodes[node_id].update(leaf=False, f=f, thr=thr, gain=gain)
            self.nodes[node_id]["l"] = build(idx[mask], depth + 1)
            self.nodes[node_id]["r"] = build(idx[~mask], depth + 1)
            return node_id

        build(np.arange(len(y)), 0)
        s = self.importance_.sum()
        self.feature_importances_ = self.importance_ / s if s else self.importance_
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float)
        out = np.empty(len(X))
        stack = [(0, np.arange(len(X)))]
        while stack:
            nid, idx = stack.pop()
            node = self.nodes[nid]
            if node["leaf"] or len(idx) == 0:
                out[idx] = node["p"]
                continue
            m = X[idx, node["f"]] <= node["thr"]
            stack.append((node["l"], idx[m]))
            stack.append((node["r"], idx[~m]))
        return np.column_stack([1 - out, out])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def depth(self):
        def d(i):
            n = self.nodes[i]
            return 0 if n["leaf"] else 1 + max(d(n["l"]), d(n["r"]))
        return d(0)

    def describe(self, names, max_depth=3):
        lines = []

        def walk(i, depth):
            n = self.nodes[i]
            pad = "  " * depth
            if n["leaf"] or depth >= max_depth:
                lines.append(f"{pad}-> P(1)={n['p']:.3f} (n={n['n']})")
                return
            lines.append(f"{pad}if {names[n['f']]} <= {n['thr']:.3f}:")
            walk(n["l"], depth + 1)
            lines.append(f"{pad}else:")
            walk(n["r"], depth + 1)

        walk(0, 0)
        return "\n".join(lines)
