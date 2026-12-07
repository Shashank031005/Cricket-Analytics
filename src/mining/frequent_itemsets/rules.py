from itertools import combinations


def association_rules(frequent, n, min_confidence, max_consequent=1, consequent_prefix=None):
    rules = []
    for itemset, count in frequent.items():
        if len(itemset) < 2:
            continue
        items = sorted(itemset)
        for size in range(1, min(max_consequent, len(items) - 1) + 1):
            for cons in combinations(items, size):
                if consequent_prefix and not all(c.startswith(consequent_prefix) for c in cons):
                    continue
                ante = frozenset(items) - set(cons)
                cons = frozenset(cons)
                if ante not in frequent or cons not in frequent:
                    continue
                conf = count / frequent[ante]
                if conf < min_confidence:
                    continue
                sup, p_a, p_c = count / n, frequent[ante] / n, frequent[cons] / n
                lift = conf / p_c
                conviction = (1 - p_c) / (1 - conf) if conf < 1 else float("inf")
                rules.append({"antecedent": sorted(ante), "consequent": sorted(cons), "support": round(sup, 5),
                              "confidence": round(conf, 5), "lift": round(lift, 4),
                              "leverage": round(sup - p_a * p_c, 5),
                              "conviction": round(conviction, 4) if conviction != float("inf") else None})
    return rules


def drop_redundant(rules):
    key = {}
    for r in rules:
        key.setdefault(tuple(r["consequent"]), []).append(r)
    kept = []
    for group in key.values():
        for r in group:
            a = set(r["antecedent"])
            if not any(set(o["antecedent"]) < a and o["confidence"] >= r["confidence"] for o in group):
                kept.append(r)
    return kept


def closed_itemsets(frequent):
    return {s: c for s, c in frequent.items()
            if not any(s < t and c == ct for t, ct in frequent.items() if len(t) == len(s) + 1)}


def maximal_itemsets(frequent):
    return {s: c for s, c in frequent.items() if not any(s < t for t in frequent if len(t) == len(s) + 1)}
