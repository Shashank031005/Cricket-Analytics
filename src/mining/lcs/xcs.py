import numpy as np


class XCSClassifier:
    __slots__ = ("cond", "action", "p", "eps", "F", "exp", "num", "ts", "as_size")

    def __init__(self, cond, action, p0, eps0, F0, ts):
        self.cond, self.action, self.p, self.eps, self.F = cond, action, p0, eps0, F0
        self.exp, self.num, self.ts, self.as_size = 0, 1, ts, 1.0

    def matches(self, state):
        return all(c == "#" or c == s for c, s in zip(self.cond, state))

    def specificity(self):
        return sum(c != "#" for c in self.cond) / len(self.cond)


class XCS:
    def __init__(self, n_actions=4, N=400, beta=0.2, alpha=0.1, eps0=25.0, nu=5.0, gamma=0.71, theta_ga=25,
                 chi=0.8, mu=0.04, theta_del=20, delta=0.1, p_hash=0.5, p_explore=0.5, theta_mna=4, seed=42):
        self.n_actions, self.N, self.beta, self.alpha, self.eps0, self.nu = n_actions, N, beta, alpha, eps0, nu
        self.theta_ga, self.chi, self.mu, self.theta_del, self.delta = theta_ga, chi, mu, theta_del, delta
        self.p_hash, self.p_explore, self.theta_mna = p_hash, p_explore, theta_mna
        self.rng = np.random.default_rng(seed)
        self.population, self.t = [], 0

    def _numerosity(self):
        return sum(c.num for c in self.population)

    def _cover(self, state, missing):
        cond = "".join("#" if self.rng.random() < self.p_hash else ch for ch in state)
        return XCSClassifier(cond, missing, 10.0, 0.0, 10.0, self.t)

    def match_set(self, state):
        ms = [c for c in self.population if c.matches(state)]
        while len({c.action for c in ms}) < self.theta_mna:
            missing = [a for a in range(self.n_actions) if a not in {c.action for c in ms}]
            cl = self._cover(state, int(self.rng.choice(missing)))
            self.population.append(cl)
            ms.append(cl)
            self._delete()
            ms = [c for c in ms if c in self.population]
        return ms

    def prediction_array(self, ms):
        pa = np.full(self.n_actions, np.nan)
        for a in range(self.n_actions):
            sel = [c for c in ms if c.action == a]
            if sel:
                fs = sum(c.F for c in sel)
                pa[a] = sum(c.p * c.F for c in sel) / fs if fs > 0 else 0.0
        return pa

    def choose(self, state, explore=True):
        ms = self.match_set(state)
        pa = self.prediction_array(ms)
        if explore and self.rng.random() < self.p_explore:
            avail = np.where(~np.isnan(pa))[0]
            a = int(self.rng.choice(avail))
        else:
            a = int(np.nanargmax(pa))
        return a, ms, pa

    def update(self, aset, reward):
        total_num = sum(c.num for c in aset)
        for c in aset:
            c.exp += 1
            rate = max(self.beta, 1.0 / c.exp)
            c.p += rate * (reward - c.p)
            c.eps += rate * (abs(reward - c.p) - c.eps)
            c.as_size += rate * (total_num - c.as_size)
        kappas = [1.0 if c.eps < self.eps0 else self.alpha * (c.eps / self.eps0) ** -self.nu for c in aset]
        acc = sum(k * c.num for k, c in zip(kappas, aset))
        for k, c in zip(kappas, aset):
            c.F += self.beta * (k * c.num / acc - c.F)

    def step(self, state, table, trace=None):
        self.t += 1
        a, ms, pa = self.choose(state)
        r = table.reward(state, a)
        aset = [c for c in ms if c.action == a]
        before = [(c.cond, round(c.p, 1), round(c.eps, 1), round(c.F, 3), c.num) for c in aset]
        self.update(aset, r)
        self._ga(aset, state)
        if trace is not None:
            trace.append({"state": state, "match_set_size": len(ms), "prediction_array": [None if np.isnan(x) else round(float(x), 1) for x in pa],
                          "action": a, "reward": round(r, 1), "action_set_before": before,
                          "action_set_after": [(c.cond, round(c.p, 1), round(c.eps, 1), round(c.F, 3), c.num) for c in aset]})
        return r

    def _ga(self, aset, state):
        if not aset or self.t - np.mean([c.ts for c in aset]) < self.theta_ga:
            return
        for c in aset:
            c.ts = self.t
        fit = np.array([c.F for c in aset])
        p = fit / fit.sum() if fit.sum() > 0 else None
        i, j = self.rng.choice(len(aset), 2, p=p) if len(aset) > 1 else (0, 0)
        kids = []
        for par in (aset[i], aset[j]):
            kids.append(XCSClassifier(par.cond, par.action, par.p, par.eps, par.F * 0.1, self.t))
        if self.rng.random() < self.chi and len(kids[0].cond) > 1:
            cut = int(self.rng.integers(1, len(kids[0].cond)))
            c0, c1 = kids[0].cond, kids[1].cond
            kids[0].cond, kids[1].cond = c0[:cut] + c1[cut:], c1[:cut] + c0[cut:]
        for k in kids:
            k.cond = "".join((ch if ch == "#" else "#") if (self.rng.random() < self.mu and ch != "#") else
                             (state[x] if (self.rng.random() < self.mu and ch == "#") else ch) for x, ch in enumerate(k.cond))
            if self.rng.random() < self.mu:
                k.action = int(self.rng.integers(self.n_actions))
            if not self._subsumed(k, aset):
                self.population.append(k)
        self._delete()

    def _subsumed(self, kid, aset):
        for c in aset:
            if c.exp > 20 and c.eps < self.eps0 and c.action == kid.action and c.specificity() <= kid.specificity() and \
                    all(a == "#" or a == b for a, b in zip(c.cond, kid.cond)):
                c.num += 1
                return True
        return False

    def _delete(self):
        while self._numerosity() > self.N:
            avg_fit = sum(c.F for c in self.population) / max(self._numerosity(), 1)
            votes = []
            for c in self.population:
                v = c.as_size * c.num
                if c.exp > self.theta_del and c.F / c.num < self.delta * avg_fit:
                    v *= avg_fit / (c.F / c.num)
                votes.append(v)
            votes = np.array(votes)
            k = int(self.rng.choice(len(self.population), p=votes / votes.sum()))
            c = self.population[k]
            if c.num > 1:
                c.num -= 1
            else:
                self.population.pop(k)

    def decide(self, state):
        ms = [c for c in self.population if c.matches(state)]
        pa = self.prediction_array(ms) if ms else np.full(self.n_actions, np.nan)
        return int(np.nanargmax(pa)) if not np.all(np.isnan(pa)) else 0
