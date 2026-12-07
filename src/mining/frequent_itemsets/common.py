from itertools import combinations


def min_count(n_transactions, min_support):
    return max(1, int(-(-min_support * n_transactions // 1)))


def as_sorted(transactions):
    return [tuple(sorted(t)) for t in transactions]


def item_counts(txs):
    counts = {}
    for t in txs:
        for i in t:
            counts[i] = counts.get(i, 0) + 1
    return counts


def join_prune(frequent_prev, k):
    prev = sorted(frequent_prev)
    prev_set = set(prev)
    out = []
    for a in range(len(prev)):
        for b in range(a + 1, len(prev)):
            x, y = prev[a], prev[b]
            if x[:-1] != y[:-1]:
                break
            cand = x + (y[-1],)
            if all(sub in prev_set for sub in combinations(cand, k - 1)):
                out.append(cand)
    return out


def count_candidates(txs, cands, k):
    cset = set(cands)
    counts = dict.fromkeys(cands, 0)
    for t in txs:
        if len(t) >= k:
            for sub in combinations(t, k):
                if sub in cset:
                    counts[sub] += 1
    return counts


def build_tidsets(txs):
    tids = {}
    for idx, t in enumerate(txs):
        bit = 1 << idx
        for i in t:
            tids[i] = tids.get(i, 0) | bit
    return tids


def popcount(x):
    return x.bit_count()


def to_frozen(result):
    return {frozenset(k): v for k, v in result.items()}
