from . import apriori
from .common import as_sorted, count_candidates, min_count, to_frozen


def mine(transactions, min_support, partitions=4):
    txs = as_sorted(transactions)
    n = len(txs)
    size = -(-n // partitions)
    local = set()
    for p in range(partitions):
        part = [frozenset(t) for t in txs[p * size:(p + 1) * size]]
        if part:
            found, _ = apriori.mine(part, min_support)
            local |= {tuple(sorted(s)) for s in found}
    need = min_count(n, min_support)
    result = {}
    by_len = {}
    for c in local:
        by_len.setdefault(len(c), []).append(c)
    for k, cands in by_len.items():
        counts = count_candidates(txs, cands, k)
        result.update({c: v for c, v in counts.items() if v >= need})
    return to_frozen(result), {"candidates": len(local), "passes": 2, "partitions": partitions}
