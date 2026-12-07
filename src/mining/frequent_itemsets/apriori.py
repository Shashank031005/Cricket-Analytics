from .common import as_sorted, count_candidates, item_counts, join_prune, min_count, to_frozen


def mine(transactions, min_support):
    txs = as_sorted(transactions)
    need = min_count(len(txs), min_support)
    freq = {(i,): c for i, c in item_counts(txs).items() if c >= need}
    result, level, k, candidates = dict(freq), freq, 2, len(freq)
    passes = 1
    while level:
        cands = join_prune(level, k)
        candidates += len(cands)
        if not cands:
            break
        counts = count_candidates(txs, cands, k)
        level = {c: n for c, n in counts.items() if n >= need}
        result.update(level)
        k += 1
        passes += 1
    return to_frozen(result), {"candidates": candidates, "passes": passes}
