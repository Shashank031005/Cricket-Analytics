import numpy as np


class Classifier:
    __slots__ = ("cond", "action", "strength", "experience")

    def __init__(self, cond, action, strength):
        self.cond, self.action, self.strength, self.experience = cond, action, strength, 0

    def matches(self, state):
        return all(c == "#" or c == s for c, s in zip(self.cond, state))

    def specificity(self):
        return sum(c != "#" for c in self.cond) / len(self.cond)


class BucketBrigadeLCS:
    def __init__(self, n_actions=4, max_size=300, s0=200.0, c_bid=0.1, bid_noise=0.05, life_tax=0.002, bid_tax=0.01,
                 hash_prob=0.5, ga_period=25, seed=42):
        self.n_actions, self.max_size, self.s0 = n_actions, max_size, s0
        self.c_bid, self.noise, self.life_tax, self.bid_tax = c_bid, bid_noise, life_tax, bid_tax
        self.hash_prob, self.ga_period = hash_prob, ga_period
        self.rng = np.random.default_rng(seed)
        self.population, self.episode_count = [], 0

    def _cover(self, state):
        cond = "".join("#" if self.rng.random() < self.hash_prob else c for c in state)
        cl = Classifier(cond, int(self.rng.integers(self.n_actions)), self.s0)
        self.population.append(cl)
        self._trim()
        return cl

    def _trim(self):
        while len(self.population) > self.max_size:
            i = int(np.argmin([c.strength for c in self.population]))
            self.population.pop(i)

    def bid(self, cl):
        return self.c_bid * cl.strength * (0.2 + 0.8 * cl.specificity())

    def match_set(self, state):
        m = [c for c in self.population if c.matches(state)]
        if not m:
            m = [self._cover(state)]
        return m

    def act(self, state, explore=True):
        ms = self.match_set(state)
        bids = [self.bid(c) + (self.rng.normal(0, self.noise * self.bid(c)) if explore else 0.0) for c in ms]
        winner = ms[int(np.argmax(bids))]
        return winner, ms, bids

    def decide(self, state):
        by_action = {}
        for c in self.match_set(state):
            by_action.setdefault(c.action, []).append(self.bid(c))
        return max(by_action, key=lambda a: max(by_action[a]))

    def run_episode(self, states, table, trace=None):
        prev, total = None, 0.0
        for t, s in enumerate(states):
            winner, ms, bids = self.act(s)
            b = self.bid(winner)
            before = {id(c): c.strength for c in ms}
            winner.strength -= b
            if prev is not None:
                prev.strength += b
            r = table.reward(s, winner.action)
            winner.strength += r
            winner.experience += 1
            for c in ms:
                if c is not winner:
                    c.strength -= self.bid_tax * self.bid(c)
            for c in self.population:
                c.strength *= (1 - self.life_tax)
            total += r
            if trace is not None:
                trace.append({"step": t, "state": s, "match_set": [{"cond": c.cond, "action": c.action, "strength_before": round(before[id(c)], 2),
                                                                     "bid": round(bd, 2)} for c, bd in zip(ms, bids)],
                              "winner": {"cond": winner.cond, "action": winner.action, "bid": round(b, 2)},
                              "paid_to_previous": None if prev is None else {"cond": prev.cond, "amount": round(b, 2)},
                              "reward": round(r, 2), "winner_strength_after": round(winner.strength, 2)})
            prev = winner
        self.episode_count += 1
        if self.episode_count % self.ga_period == 0:
            self.genetic_step()
        return total

    def genetic_step(self):
        if len(self.population) < 4:
            return
        s = np.array([c.strength for c in self.population])
        p = s / s.sum()
        i, j = self.rng.choice(len(self.population), 2, replace=False, p=p)
        a, b = self.population[i], self.population[j]
        cut = int(self.rng.integers(1, len(a.cond)))
        for cond, act in ((a.cond[:cut] + b.cond[cut:], a.action), (b.cond[:cut] + a.cond[cut:], b.action)):
            cond = "".join(("#" if self.rng.random() < 0.5 else ("01"[self.rng.integers(2)])) if self.rng.random() < 0.05 else c for c in cond)
            if self.rng.random() < 0.1:
                act = int(self.rng.integers(self.n_actions))
            self.population.append(Classifier(cond, act, (a.strength + b.strength) / 2 * 0.9))
        self._trim()
