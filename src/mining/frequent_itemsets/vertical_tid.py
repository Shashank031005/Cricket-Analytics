from .common import as_sorted, build_tidsets, min_count, popcount, to_frozen


def mine(transactions, min_support):
    txs = as_sorted(transactions)
    need = min_count(len(txs), min_support)
    tids = build_tidsets(txs)
    items = sorted((i, t) for i, t in tids.items() if popcount(t) >= need)
    result, stats = {}, {"intersections": 0}

    def recurse(prefix, cls):
        for idx, (item, tid) in enumerate(cls):
            itemset = prefix + (item,)
            result[itemset] = popcount(tid)
            nxt = []
            for item2, tid2 in cls[idx + 1:]:
                stats["intersections"] += 1
                both = tid & tid2
                if popcount(both) >= need:
                    nxt.append((item2, both))
            if nxt:
                recurse(itemset, nxt)

    recurse((), items)
    return to_frozen(result), {"candidates": stats["intersections"], "passes": 1}
