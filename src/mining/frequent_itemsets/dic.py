from itertools import combinations

from .common import as_sorted, min_count, to_frozen


def mine(transactions, min_support, interval=2000):
    txs = [frozenset(t) for t in as_sorted(transactions)]
    n = len(txs)
    need = min_count(n, min_support)
    items = sorted({i for t in txs for i in t})
    counting = {(i,): [0, 0] for i in items}
    suspected, completed, result = set(), {}, {}
    pos, started, checks = 0, len(counting), 0
    while counting:
        block = [txs[(pos + j) % n] for j in range(min(interval, n))]
        for cand, state in counting.items():
            cs = set(cand)
            hits = sum(1 for t in block if cs <= t)
            take = min(len(block), n - state[1])
            if take < len(block):
                hits = sum(1 for t in block[:take] if cs <= t)
            state[0] += hits
            state[1] += take
        pos = (pos + len(block)) % n
        for cand in [c for c, s in counting.items() if s[1] >= n]:
            count = counting.pop(cand)[0]
            completed[cand] = count
            if count >= need:
                result[cand] = count
        for cand, s in counting.items():
            if s[0] >= need:
                suspected.add(cand)
        for cand in list(completed):
            if completed[cand] >= need:
                suspected.add(cand)
        by_len = {}
        for c in suspected:
            by_len.setdefault(len(c), []).append(c)
        for length, group in by_len.items():
            group.sort()
            for a in range(len(group)):
                for b in range(a + 1, len(group)):
                    x, y = group[a], group[b]
                    if x[:-1] != y[:-1]:
                        break
                    cand = x + (y[-1],)
                    checks += 1
                    if cand in counting or cand in completed:
                        continue
                    if all(sub in suspected for sub in combinations(cand, length)):
                        counting[cand] = [0, 0]
                        started += 1
    return to_frozen(result), {"candidates": started, "passes": "cyclic", "interval": interval}
