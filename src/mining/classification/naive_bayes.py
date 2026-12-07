import numpy as np


class NaiveBayes:
    def __init__(self, alpha=1.0, n_bins=6):
        self.alpha, self.n_bins = alpha, n_bins

    def _bin(self, X):
        out = np.empty(X.shape, dtype=int)
        for f in range(X.shape[1]):
            out[:, f] = np.searchsorted(self.edges_[f], X[:, f], side="right")
        return out

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        self.edges_ = []
        for f in range(X.shape[1]):
            q = np.unique(np.quantile(X[:, f], np.linspace(0, 1, self.n_bins + 1)[1:-1]))
            self.edges_.append(q)
        B = self._bin(X)
        self.k_ = self.n_bins
        self.prior_ = np.array([(y == c).mean() for c in (0, 1)])
        self.counts_ = np.zeros((X.shape[1], 2, self.k_))
        for f in range(X.shape[1]):
            for c in (0, 1):
                self.counts_[f, c] = np.bincount(B[y == c, f], minlength=self.k_)[:self.k_]
        return self

    def predict_proba(self, X):
        B = self._bin(np.asarray(X, float))
        logp = np.log(np.maximum(self.prior_, 1e-12))[None, :].repeat(len(B), 0)
        for f in range(B.shape[1]):
            for c in (0, 1):
                cnt = self.counts_[f, c]
                n_used = len(self.edges_[f]) + 1
                probs = (cnt[:n_used] + self.alpha) / (cnt.sum() + self.alpha * n_used)
                logp[:, c] += np.log(np.maximum(probs[B[:, f]], 1e-12))
        logp -= logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        p /= p.sum(axis=1, keepdims=True)
        return p

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
