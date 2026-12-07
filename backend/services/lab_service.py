import numpy as np
import pandas as pd

from config.experiment_registry import INDEX
from backend.services.common import BadRequest, NotFound, S, read_json
from src.feature_engineering import cluster_features as CF
from src.mining.clustering import algorithms as CA
from src.mining.frequent_itemsets import rules as FR
from src.mining.frequent_itemsets.registry import ALGORITHMS

EXP = S.experiments_dir
_TX = {}
MAX_TX = 30000


def fim_sets():
    return sorted(_transactions().keys())


def _transactions():
    if not _TX:
        _TX.update(pd.read_pickle(S.transactions_dir / "transactions.pkl.gz"))
    return _TX


def fim_results():
    return read_json(EXP / "frequent_itemsets" / "results.json")


def spark_results():
    spark_dir = S.outputs_dir / "statistics" / "spark"
    return {
        "summary": read_json(spark_dir / "spark_mining_summary.json"),
        "classification": read_json(spark_dir / "spark_classification.json"),
    }


def fim_run(set_name, algorithm, min_support, min_confidence, max_rules=40):
    tx = _transactions()
    if set_name not in tx:
        raise BadRequest(f"unknown transaction set; choose from {sorted(tx)}")
    if algorithm not in ALGORITHMS and algorithm != "spark_fpgrowth":
        raise BadRequest(f"unknown algorithm; choose from {sorted(ALGORITHMS) + ['spark_fpgrowth']}")
    if not 0.005 <= min_support <= 0.9 or not 0.1 <= min_confidence <= 1.0:
        raise BadRequest("min_support must be in [0.005, 0.9] and min_confidence in [0.1, 1.0]")
    data = tx[set_name]
    if algorithm == "spark_fpgrowth":
        try:
            from pyspark.ml.fpm import FPGrowth
            from pyspark.sql import SparkSession
        except ImportError as exc:
            raise BadRequest("PySpark is required for Spark FPGrowth. Install project requirements first.") from exc
        from time import perf_counter
        sampled = len(data) > MAX_TX
        if sampled:
            data = [data[i] for i in np.random.default_rng(42).choice(len(data), MAX_TX, replace=False)]
        spark = (SparkSession.builder.appName("cricket-analytics-api-fpgrowth").master("local[*]")
                 .config("spark.sql.shuffle.partitions", "8").getOrCreate())
        spark.sparkContext.setLogLevel("WARN")
        try:
            sdf = spark.createDataFrame([(sorted(items),) for items in data], ["items"])
            start = perf_counter()
            model = FPGrowth(itemsCol="items", minSupport=float(min_support), minConfidence=float(min_confidence)).fit(sdf)
            itemsets_df = model.freqItemsets.orderBy("freq", ascending=False)
            rules_df = model.associationRules.orderBy("lift", ascending=False)
            itemset_count = itemsets_df.count()
            rule_count = rules_df.count()
            top_itemsets = [{"items": r["items"], "count": int(r["freq"]), "support": round(int(r["freq"]) / len(data), 4)}
                            for r in itemsets_df.limit(50).collect()]
            top_rules = [{"antecedent": r["antecedent"], "consequent": r["consequent"],
                          "confidence": round(float(r["confidence"]), 4), "lift": round(float(r["lift"]), 4),
                          "support": round(float(r["support"]), 4), "leverage": None} for r in rules_df.limit(max_rules).collect()]
            return {"set": set_name, "algorithm": algorithm, "engine": "Apache Spark MLlib FPGrowth",
                    "transactions_used": len(data), "sampled": sampled, "min_support": min_support,
                    "min_confidence": min_confidence, "runtime_seconds": round(perf_counter()-start, 4),
                    "itemsets": itemset_count, "closed": None, "maximal": None, "rules": rule_count,
                    "top_itemsets": top_itemsets, "top_rules": top_rules}
        finally:
            spark.stop()
    if len(data) > MAX_TX:
        data = [data[i] for i in np.random.default_rng(42).choice(len(data), MAX_TX, replace=False)]
    from time import perf_counter
    t = perf_counter()
    freq, stats = ALGORITHMS[algorithm](data, min_support)
    secs = perf_counter() - t
    if len(freq) > 200000:
        raise BadRequest("too many itemsets; raise min_support")
    n = len(data)
    prefix = {"A": "Result=", "B": "Dismissal=", "C": "Outcome=", "D": "TeamResult="}[set_name[0]]
    rules = FR.association_rules(freq, n, min_confidence, 1, prefix)
    top_items = sorted(freq.items(), key=lambda kv: (-kv[1], len(kv[0])))[:50]
    return {"set": set_name, "algorithm": algorithm, "transactions_used": n, "sampled": len(tx[set_name]) > MAX_TX, "min_support": min_support,
            "min_confidence": min_confidence, "runtime_seconds": round(secs, 4), "itemsets": len(freq), "stats": stats, "rules": len(rules),
            "closed": len(FR.closed_itemsets(freq)), "maximal": len(FR.maximal_itemsets(freq)),
            "top_itemsets": [{"items": sorted(k), "support": round(v / n, 4), "count": v} for k, v in top_items],
            "top_rules": sorted(rules, key=lambda r: -r["lift"])[:max_rules]}


def saved(kind, name=None):
    folder = EXP / kind
    if name is None:
        return sorted(p.stem for p in [folder / f for f in LISTS.get(kind, [])] if p.is_file()) if kind in LISTS else _list_saved(folder)
    return read_json(folder / f"{name}.json")


LISTS = {}


def _list_saved(folder):
    names = INDEX.get(folder.name, [])
    return [n for n in names if (folder / f"{n}.json").is_file()]


def cluster_run(entity, algorithm, k, seed=42):
    builders = {"batters_ipl": lambda: CF.batter_entities("ipl", 300), "batters_t20i": lambda: CF.batter_entities("t20i", 200),
                "batters_odi": lambda: CF.batter_entities("odi", 1000), "bowlers_ipl": lambda: CF.bowler_entities("ipl", 300),
                "bowlers_t20i": lambda: CF.bowler_entities("t20i", 200), "bowlers_odi": lambda: CF.bowler_entities("odi", 600),
                "teams_ipl_seasons": CF.team_entities, "innings_ipl": lambda: CF.innings_entities("ipl"),
                "chase_states_ipl": lambda: CF.chase_state_entities("ipl", 3000)}
    if entity not in builders:
        raise BadRequest(f"unknown entity; choose from {sorted(builders)}")
    if not 2 <= k <= 10:
        raise BadRequest("k must be between 2 and 10")
    df = builders[entity]()
    X = ((df - df.mean()) / df.std().replace(0, 1)).clip(-5, 5).to_numpy()
    if len(X) > 1500 and algorithm in ("kmedoids", "hierarchical_ward", "hierarchical_single", "hierarchical_complete", "hierarchical_average", "hierarchical_centroid", "dbscan"):
        idx = np.random.default_rng(seed).choice(len(X), 1500, replace=False)
        X, df = X[idx], df.iloc[idx]
    runs = {"kmeans": lambda: CA.kmeans(X, k, seed), "kmedoids": lambda: CA.kmedoids(X, k, seed), "divisive": lambda: CA.divisive(X, k, seed),
            "gmm_em": lambda: CA.gmm_em(X, k, seed), "grid_based": lambda: CA.grid_cluster(X, 8),
            "dbscan": lambda: CA.dbscan(X, CA.suggest_eps(X, 5, 0.9), 5)}
    for m in ("ward", "single", "complete", "average", "centroid"):
        runs[f"hierarchical_{m}"] = (lambda m=m: CA.agglomerative(X, k, m))
    if algorithm not in runs:
        raise BadRequest(f"unknown algorithm; choose from {sorted(runs)}")
    lab, info = runs[algorithm]()
    ev = CA.evaluate(X, lab)
    prof = df.assign(cluster=lab).groupby("cluster").mean().round(3).reset_index().to_dict("records")
    from sklearn.decomposition import PCA
    xy = PCA(2).fit_transform(X)
    pts = np.random.default_rng(seed).choice(len(X), min(1200, len(X)), replace=False)
    return {"entity": entity, "algorithm": algorithm, "k": k, "rows": int(len(X)), "metrics": ev, "params": info,
            "profiles": prof, "pca": [[round(float(xy[i, 0]), 3), round(float(xy[i, 1]), 3), int(lab[i]), str(df.index[i])] for i in pts]}


def ga_results():
    return read_json(EXP / "genetic_algorithm" / "results.json")


def ga_run(generations=40, population=60, crossover=0.9, mutation=None, seed=1):
    from src.mining.evolutionary import xi_problem as XP
    from src.mining.evolutionary.genetic_algorithm import GeneticAlgorithm
    if not (5 <= generations <= 150 and 10 <= population <= 200 and 0 <= crossover <= 1):
        raise BadRequest("generations 5-150, population 10-200, crossover 0-1")
    pool = XP.build_pool()
    fit = XP.make_fitness(pool)
    ga = GeneticAlgorithm(fit, len(pool), population, crossover, mutation, elitism=1, init_density=XP.XI / len(pool), seed=seed)
    res = ga.run(generations, record_first=1)
    names = pool.player.tolist()
    tr = res["traces"][0]
    return {"history": [{k: v for k, v in h.items() if k != "best_chromosome"} for h in res["history"]],
            "best_fitness": res["best_fitness"], "best_xi": [names[i] for i in np.where(res["best"] == 1)[0]],
            "generation0_trace": {"fitness": tr["fitness_before"].round(3).tolist()[:12], "parents": tr["parents"][:12],
                                  "crossover_points": tr["crossover_points"][:6], "bit_flips": tr["bit_flips"]}}


def lcs_results():
    return read_json(EXP / "lcs" / "results.json")
