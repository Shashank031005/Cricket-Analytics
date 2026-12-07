import json
import random
import sys
import tracemalloc
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from config.settings import get_settings
from src.mining.frequent_itemsets import rules as R
from src.mining.frequent_itemsets.registry import ALGORITHMS
from src.utils.logging import get_logger

log = get_logger("fim")
S = get_settings()
OUT = S.experiments_dir / "frequent_itemsets"
SEED = S.random_seed
CONSEQUENT = {"A": "Result=", "B": "Dismissal=", "C": "Outcome=", "D": "TeamResult="}
COMPARE_SETS = ["A_innings_ipl", "B_batter_ipl", "C_chase_ipl", "D_bowling_ipl"]
SUPPORTS = [0.05, 0.1, 0.2]


def run(name, tx, sup):
    fn = ALGORITHMS[name]
    t = perf_counter()
    res, stats = fn(tx, sup)
    return res, stats, perf_counter() - t


def memory_peak(name, tx, sup):
    tracemalloc.start()
    ALGORITHMS[name](tx, sup)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return round(peak / 1e6, 2)


def compare(sets):
    rows = []
    for key in COMPARE_SETS:
        tx = sets[key]
        for sup in SUPPORTS:
            ref, _, _ = run("apriori", tx, sup)
            for name in ALGORITHMS:
                res, stats, secs = run(name, tx, sup)
                rows.append({"set": key, "transactions": len(tx), "min_support": sup, "algorithm": name,
                             "seconds": round(secs, 3), "itemsets": len(res), "candidates": stats.get("candidates"),
                             "correct_vs_apriori": res == ref,
                             "extra": {k: v for k, v in stats.items() if k not in ("candidates", "passes")}})
                log.info("%s %s %s %.2fs", key, sup, name, secs)
    return rows


def memory(sets):
    tx = sets["A_innings_ipl"]
    return [{"algorithm": n, "set": "A_innings_ipl", "min_support": 0.05, "peak_mb": memory_peak(n, tx, 0.05)}
            for n in ALGORITHMS]


def scalability(sets):
    tx = sets["C_chase_odi"]
    rng = random.Random(SEED)
    rows = []
    for size in (5000, 10000, 25000, 50000, len(tx)):
        sample = rng.sample(tx, size) if size < len(tx) else tx
        for name in ("apriori", "fp_growth", "hash_apriori", "partition_apriori", "eclat", "declat", "aclose", "pincer_search"):
            res, _, secs = run(name, sample, 0.05)
            rows.append({"transactions": size, "algorithm": name, "seconds": round(secs, 3), "itemsets": len(res)})
        log.info("scalability %s", size)
    return rows


def sensitivity(sets):
    rows = []
    for key, tx in sets.items():
        for sup in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3):
            res, _, secs = run("fp_growth", tx, sup)
            sizes = pd.Series([len(s) for s in res]).value_counts().sort_index().to_dict()
            rows.append({"set": key, "min_support": sup, "itemsets": len(res), "seconds": round(secs, 3),
                         "size_distribution": {int(k): int(v) for k, v in sizes.items()}})
    return rows


def rule_mining(sets):
    out = {}
    for key, tx in sets.items():
        sup = 0.02 if "odi" not in key else 0.03
        freq, _, _ = run("fp_growth", tx, sup)
        n = len(tx)
        allr = R.association_rules(freq, n, 0.5, max_consequent=1, consequent_prefix=CONSEQUENT[key[0]])
        strong = [r for r in allr if r["confidence"] >= 0.8 and r["lift"] >= 1.2]
        nonred = R.drop_redundant(allr)
        top = sorted([r for r in nonred if r["support"] >= 0.03], key=lambda r: -r["lift"])[:15]
        out[key] = {"transactions": n, "min_support": sup, "min_confidence": 0.5, "frequent_itemsets": len(freq),
                    "closed": len(R.closed_itemsets(freq)), "maximal": len(R.maximal_itemsets(freq)),
                    "rules": len(allr), "strong_rules": len(strong), "non_redundant": len(nonred), "top_by_lift": top,
                    "scatter": [[r["confidence"], r["lift"], r["support"]] for r in
                                random.Random(SEED).sample(allr, min(400, len(allr)))]}
        log.info("rules %s %d", key, len(allr))
    return out


def main():
    sets = pd.read_pickle(S.transactions_dir / "transactions.pkl.gz")
    result = {"seed": SEED, "comparison": compare(sets), "memory": memory(sets), "scalability": scalability(sets),
              "sensitivity": sensitivity(sets), "rules": rule_mining(sets)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result), encoding="utf-8")
    df = pd.DataFrame(result["comparison"])
    print("all correct:", bool(df.correct_vs_apriori.all()), "rows", len(df))
    print(df[df.min_support == 0.1].pivot(index="algorithm", columns="set", values="seconds").round(2).to_string())
    print(pd.DataFrame(result["memory"]).to_string())
    print(pd.DataFrame(result["scalability"]).pivot(index="algorithm", columns="transactions", values="seconds").round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
