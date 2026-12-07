from .common import as_sorted, build_tidsets, min_count, popcount, to_frozen


def mine(transactions, min_support):
    txs = as_sorted(transactions)
    n = len(txs)
    need = min_count(n, min_support)
    full = (1 << n) - 1
    tids = build_tidsets(txs)
    items = sorted((i, tids[i]) for i in tids if popcount(tids[i]) >= need)
    result, ops = {}, {"diffs": 0}

    def recurse(prefix, support, cls):
        for idx, (item, diff, sup) in enumerate(cls):
            itemset = prefix + (item,)
            result[itemset] = sup
            nxt = []
            for item2, diff2, _ in cls[idx + 1:]:
                ops["diffs"] += 1
                d = diff2 & ~diff
                s = sup - popcount(d)
                if s >= need:
                    nxt.append((item2, d, s))
            if nxt:
                recurse(itemset, sup, nxt)

    first = []
    for idx, (item, tid) in enumerate(items):
        first.append((item, full & ~tid, popcount(tid)))
    for idx, (item, diff, sup) in enumerate(first):
        itemset = (item,)
        result[itemset] = sup
        nxt = []
        for item2, tid2 in items[idx + 1:]:
            ops["diffs"] += 1
            d = tids[item] & ~tid2
            s = sup - popcount(d)
            if s >= need:
                nxt.append((item2, d, s))
        if nxt:
            recurse(itemset, sup, nxt)
    return to_frozen(result), {"candidates": ops["diffs"], "passes": 1, "name": "dEclat (diffsets)"}
