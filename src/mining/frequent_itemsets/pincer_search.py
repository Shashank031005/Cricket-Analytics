from itertools import combinations

from .common import as_sorted, build_tidsets, join_prune, min_count, popcount, to_frozen


def support_of(itemset, tids, full):
    tid = full
    for i in itemset:
        tid &= tids[i]
    return popcount(tid)


def update_mfcs(mfcs, infrequent):
    for bad in infrequent:
        bad_set = set(bad)
        new = []
        for m in mfcs:
            if bad_set <= set(m):
                for item in bad:
                    new.append(tuple(i for i in m if i != item))
            else:
                new.append(m)
        mfcs = maximal(new)
    return mfcs


def maximal(sets):
    uniq = sorted({tuple(s) for s in sets if s}, key=len, reverse=True)
    kept = []
    for s in uniq:
        if not any(set(s) <= set(t) for t in kept):
            kept.append(s)
    return kept


def mine(transactions, min_support):
    txs = as_sorted(transactions)
    n = len(txs)
    need = min_count(n, min_support)
    tids = build_tidsets(txs)
    full = (1 << n) - 1
    freq1 = sorted(i for i in tids if popcount(tids[i]) >= need)
    mfcs = [tuple(freq1)] if freq1 else []
    mfs, level, k, counted = [], [(i,) for i in freq1], 2, len(tids)
    found = list(level)
    while level:
        cands = join_prune(level, k)
        counted += len(cands) + len(mfcs)
        for m in list(mfcs):
            if support_of(m, tids, full) >= need:
                mfs.append(m)
                mfcs.remove(m)
        freq, infreq = [], []
        for c in cands:
            if any(set(c) <= set(m) for m in mfs):
                freq.append(c)
            elif support_of(c, tids, full) >= need:
                freq.append(c)
            else:
                infreq.append(c)
        mfcs = update_mfcs(mfcs, infreq)
        found += freq
        level, k = freq, k + 1
    mfs = maximal(mfs + found)
    result = {}
    for m in maximal(mfs + [(i,) for i in freq1 if not any(i in x for x in mfs)]):
        for r in range(1, len(m) + 1):
            for sub in combinations(m, r):
                if sub not in result:
                    result[sub] = support_of(sub, tids, full)
    return to_frozen(result), {"candidates": counted, "passes": k - 1, "maximal_frequent": len(mfs)}
