from itertools import combinations

from .common import as_sorted, count_candidates, item_counts, join_prune, min_count, to_frozen

BUCKETS = 4093


def mine(transactions, min_support):
    txs = as_sorted(transactions)
    need = min_count(len(txs), min_support)
    freq1 = {(i,): c for i, c in item_counts(txs).items() if c >= need}
    keep = {k[0] for k in freq1}
    table = [0] * BUCKETS
    for t in txs:
        for pair in combinations([i for i in t if i in keep], 2):
            table[hash(pair) % BUCKETS] += 1
    result, candidates = dict(freq1), len(freq1)
    c2 = [p for p in join_prune(freq1, 2) if table[hash(p) % BUCKETS] >= need]
    pruned = len(join_prune(freq1, 2)) - len(c2)
    level, k = {}, 2
    cands = c2
    while cands:
        candidates += len(cands)
        counts = count_candidates(txs, cands, k)
        level = {c: n for c, n in counts.items() if n >= need}
        result.update(level)
        k += 1
        cands = join_prune(level, k) if level else []
    return to_frozen(result), {"candidates": candidates, "pruned_by_hash": pruned, "passes": k - 1}
