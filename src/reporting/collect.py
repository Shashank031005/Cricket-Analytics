import json

import pandas as pd

from config.experiment_registry import INDEX
from config.settings import get_settings

S = get_settings()
EXP = S.experiments_dir


def _j(path):
    return json.loads(path.read_text(encoding="utf-8"))


def best_models(folder, metric, higher=True, skip=("baseline_prior", "baseline_train_mean", "baseline_heuristic")):
    out = []
    for name in INDEX[folder]:
        d = _j(EXP / folder / f"{name}.json")
        models = {k: v for k, v in d["models"].items() if "error" not in v and metric(v) is not None}
        best = max(models, key=lambda k: metric(models[k]) * (1 if higher else -1) if k not in skip else -1e18) if models else None
        base_key = "baseline_prior" if "baseline_prior" in d["models"] else ("baseline_heuristic" if "baseline_heuristic" in d["models"] else "baseline_train_mean")
        out.append({"task": d["task"], "best": best, "best_value": metric(models[best]), "baseline": base_key, "baseline_value": metric(d["models"][base_key]),
                    "test_rows": d["split"]["test"]})
    return out


def collect():
    r = {}
    m = pd.read_pickle(S.processed_dir / "matches.pkl.gz")
    r["matches"] = m.groupby("dataset").size().to_dict()
    r["deliveries"] = {ds: int(len(pd.read_pickle(S.processed_dir / f"deliveries_{ds}.pkl.gz"))) for ds in ("ipl", "t20_wc", "odi", "odi_wc", "t20i")}
    q = _j(S.outputs_dir / "reports" / "data_quality_report.json")
    r["checks"] = {s: sum(c["status"] == s for c in q["checks"]) for s in ("pass", "warn", "fail")}
    r["checks"]["total"] = len(q["checks"])
    r["overlap"], r["chase_labels"] = q["overlap"], q["chase_labels"]
    r["venue_mapping"], r["venue_attr"] = q["venue_mapping"], q["venue_attribute_validation"]
    r["warnings"] = [c for c in q["checks"] if c["status"] == "warn"]
    fim = _j(EXP / "frequent_itemsets" / "results.json")
    cmp_ = pd.DataFrame(fim["comparison"])
    r["fim"] = {"all_correct": bool(cmp_.correct_vs_apriori.all()), "runs": int(len(cmp_)),
                "runtime_c_chase_ipl_0.1": cmp_[(cmp_.set == "C_chase_ipl") & (cmp_.min_support == 0.1)][["algorithm", "seconds", "itemsets", "candidates"]].to_dict("records"),
                "memory": fim["memory"], "scalability_max": [x for x in fim["scalability"] if x["transactions"] == max(y["transactions"] for y in fim["scalability"])],
                "rules": {k: {kk: v[kk] for kk in ("transactions", "frequent_itemsets", "closed", "maximal", "rules", "strong_rules", "non_redundant")} for k, v in fim["rules"].items()},
                "top_rules": {k: v["top_by_lift"][:3] for k, v in fim["rules"].items()}}
    r["classification"] = best_models("classification", lambda v: v.get("roc_auc"))
    r["regression"] = best_models("regression", lambda v: v.get("mae"), higher=False)
    clu = []
    for name in INDEX["clustering"]:
        d = _j(EXP / "clustering" / f"{name}.json")
        a = d["algorithms"]
        clu.append({"entity": d["entity"], "rows": d["rows"], "k": d["chosen_k"], "kmeans_silhouette": a["kmeans"]["silhouette"], "kmeans_db": a["kmeans"]["davies_bouldin"],
                    "kmeans_stability": a["kmeans"].get("stability_ari"), "dbscan_clusters": a["dbscan"]["clusters"], "dbscan_noise": a["dbscan"]["noise_pct"]})
    r["clustering"] = clu
    ga = _j(EXP / "genetic_algorithm" / "results.json")
    r["ga"] = {"ga_mean": ga["ga"]["best_fitness_mean"], "ga_std": ga["ga"]["best_fitness_std"], "ga_max": ga["ga"]["best_fitness_max"], "de_mean": ga["differential_evolution"]["best_fitness_mean"],
               "random": ga["baselines"]["random_search_same_budget"]["mean_best"], "greedy": ga["baselines"]["greedy_top11_by_bat_plus_bowl"]["fitness"],
               "best_xi": ga["ga"]["best_xi"], "pool": ga["problem"]["pool_size"],
               "schema": [{"schema_order": s["order"], "defining_length": s["defining_length"], "g0": s["trace_mean_over_100_runs"][0]} for s in ga["schema_analysis"]["schemas"]]}
    lcs = _j(EXP / "lcs" / "results.json")
    r["lcs"] = {"bb": lcs["bucket_brigade"]["final_test"], "xcs": lcs["xcs"]["final_test"], "baselines": lcs["baselines_test_ratio_of_optimal"], "env": lcs["environment"]}
    chase = {}
    for ds in ("ipl", "t20i", "t20_wc", "odi", "odi_wc"):
        st = _j(S.outputs_dir / "statistics" / "chase" / f"{ds}.json")
        import joblib
        meta = joblib.load(S.models_dir / "chase_success" / f"{ds}.joblib")["meta"]
        comp = _j(EXP / "chase_success" / f"{ds}_comparison.json")["over_end_all"]["models"]
        chase[ds] = {"chases": st["chases"], "success_rate": st["success_rate"], "model": meta["model"], "roc_auc": meta["test_metrics"]["roc_auc"], "brier": meta["test_metrics"]["brier"],
                     "ece": meta["test_metrics"]["ece"], "log_loss": meta["test_metrics"]["log_loss"], "test_chases": meta["test_chases"], "base_rate_test": meta["base_rate_test"],
                     "all_models": {k: {"roc_auc": v["roc_auc"], "brier": v["brier"], "log_loss": v["log_loss"], "accuracy": v["at_0.5"]["accuracy"]} for k, v in comp.items() if "error" not in v}}
    r["chase"] = chase
    reg = _j(S.models_dir / "prediction" / "registry.json")
    r["prediction_models"] = len(reg["models"])
    return r


if __name__ == "__main__":
    print(json.dumps(collect(), indent=1, default=str)[:9000])
