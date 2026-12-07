from itertools import combinations

from .common import as_sorted, build_tidsets, join_prune, min_count, popcount, to_frozen


def closure(tid, tids, items):
    return tuple(i for i in items if tid & tids[i] == tid)


def mine(transactions, min_support):
    txs = as_sorted(transactions)
    need = min_count(len(txs), min_support)
    tids = build_tidsets(txs)
    items = sorted(i for i in tids if popcount(tids[i]) >= need)
    level = {(i,): tids[i] for i in items}
    support = {c: popcount(t) for c, t in level.items()}
    generators, candidates = dict(support), len(items)
    k = 2
    while level:
        nxt = {}
        for cand in join_prune(level, k):
            candidates += 1
            tid = level[cand[:-1]] & tids[cand[-1]]
            sup = popcount(tid)
            if sup < need:
                continue
            subs = [cand[:j] + cand[j + 1:] for j in range(k)]
            if any(support[s] == sup for s in subs):
                continue
            nxt[cand] = tid
            support[cand] = sup
        generators.update({c: support[c] for c in nxt})
        level = nxt
        k += 1
    closed = {}
    for gen in generators:
        tid = tids[gen[0]]
        for i in gen[1:]:
            tid &= tids[i]
        closed[closure(tid, tids, items)] = popcount(tid)
    result = {}
    for c, sup in closed.items():
        for r in range(1, len(c) + 1):
            for sub in combinations(c, r):
                if result.get(sub, 0) < sup:
                    result[sub] = sup
    return to_frozen(result), {"candidates": candidates, "passes": k - 1, "closed_itemsets": len(closed),
                               "generators": len(generators)}
