import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from config.settings import get_settings
from src.mining.evolutionary import schema_theorem as ST
from src.mining.evolutionary import xi_problem as XP
from src.mining.evolutionary.extra_evolutionary import differential_evolution, random_search
from src.mining.evolutionary.genetic_algorithm import GeneticAlgorithm

S = get_settings()
OUT = S.experiments_dir / "genetic_algorithm"
GENS, POP, SEEDS = 60, 60, 30


def tolist(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(type(o))


def main():
    pool = XP.build_pool()
    fit = XP.make_fitness(pool)
    L = len(pool)
    OUT.mkdir(parents=True, exist_ok=True)
    greedy, greedy_f = XP.greedy_xi(pool, fit)
    runs = []
    for seed in range(SEEDS):
        ga = GeneticAlgorithm(fit, L, POP, 0.9, None, elitism=1, init_density=XP.XI / L, seed=seed)
        r = ga.run(GENS, record_first=1 if seed == 0 else 0)
        runs.append(r)
    best_run = max(runs, key=lambda r: r["best_fitness"])
    trace = runs[0]["traces"][0]
    first_gen = {"generation": 0, "population": trace["population_before"].tolist(), "fitness": trace["fitness_before"].round(3).tolist(),
                 "parents": trace["parents"], "crossover_points": trace["crossover_points"][:10],
                 "mating_pool_first5": trace["pool"][:5].tolist(), "after_crossover_first5": trace["after_crossover"][:5].tolist(),
                 "after_mutation_first5": trace["after_mutation"][:5].tolist(), "bit_flips": trace["bit_flips"],
                 "population_size": POP, "mutation_rate": 1.0 / L, "crossover_rate": 0.9}
    de = [differential_evolution(fit, L, XP.decode_top_k, 40, 90, seed=s) for s in range(SEEDS)]
    rs = [random_search(fit, L, XP.XI, POP * (GENS + 1), seed=s) for s in range(SEEDS)]
    ga_curve = np.mean([[h["best"] for h in r["history"]] for r in runs], 0)
    ga_mean = np.mean([[h["mean"] for h in r["history"]] for r in runs], 0)
    ga_div = np.mean([[h["diversity"] for h in r["history"]] for r in runs], 0)
    de_curve = np.mean([[h["best"] for h in r["history"]] for r in de], 0)
    names = pool.player.tolist()
    summary = {
        "problem": {"description": "Select a playing XI from a 48-player IPL pool (2021 onward)", "pool_size": L, "xi": XP.XI,
                    "chromosome": "binary vector length 48 (1 = selected)", "weights": XP.WEIGHTS,
                    "fitness": "top-6 batting impact + top-5 bowling impact + 0.3*depth - penalties (size, <5 bowlers, <5 batters) + 0.5",
                    "note": "weights are design choices, not ground truth; impacts are percentile ranks of IPL 2021+ per-innings figures"},
        "pool": pool[["player", "innings", "runs", "balls", "b_innings", "b_balls", "wickets", "bat", "bowl", "is_batter", "is_bowler"]].round(3).to_dict("records"),
        "ga": {"population": POP, "generations": GENS, "crossover": "single-point, rate 0.9", "selection": "roulette wheel",
               "mutation_rate": round(1.0 / L, 4), "elitism": 1, "seeds": SEEDS,
               "best_fitness_mean": round(float(np.mean([r["best_fitness"] for r in runs])), 4),
               "best_fitness_std": round(float(np.std([r["best_fitness"] for r in runs])), 4),
               "best_fitness_max": round(best_run["best_fitness"], 4),
               "best_xi": [names[i] for i in np.where(best_run["best"] == 1)[0]], "best_xi_size": int(best_run["best"].sum()),
               "curve_best_mean": ga_curve.round(4).tolist(), "curve_mean_fitness": ga_mean.round(4).tolist(), "diversity": ga_div.round(4).tolist(),
               "history_seed0": [{k: v for k, v in h.items() if k != "best_chromosome"} for h in runs[0]["history"]],
               "final_fitness_distribution_seed0": runs[0]["final_fitness"].round(3).tolist()},
        "baselines": {"greedy_top11_by_bat_plus_bowl": {"fitness": round(greedy_f, 4), "xi": [names[i] for i in np.where(greedy == 1)[0]]},
                      "random_search_same_budget": {"mean_best": round(float(np.mean([r["best_fitness"] for r in rs])), 4),
                                                    "std": round(float(np.std([r["best_fitness"] for r in rs])), 4)}},
        "differential_evolution": {"population": 40, "generations": 90, "F": 0.6, "CR": 0.8, "encoding": "random keys, top-11 decode",
                                   "evaluations": de[0]["evaluations"], "best_fitness_mean": round(float(np.mean([r["best_fitness"] for r in de])), 4),
                                   "best_fitness_std": round(float(np.std([r["best_fitness"] for r in de])), 4),
                                   "curve_best_mean": de_curve.round(4).tolist(),
                                   "best_xi": [names[i] for i in np.where(max(de, key=lambda r: r["best_fitness"])["best"] == 1)[0]]},
        "ga_evaluations": runs[0]["evaluations"], "trace_generation0": first_gen}
    ga_schema = GeneticAlgorithm(fit, L, POP, 0.9, None, elitism=0, init_density=XP.XI / L, seed=0)
    pop0 = ga_schema.init_population()
    f0 = ga_schema.evaluate(pop0)
    pool_best = best_run["best"]
    candidates = []
    rng = np.random.default_rng(1)
    for _ in range(400):
        k = int(rng.integers(2, 5))
        pos = sorted(rng.choice(L, k, replace=False))
        if pos[-1] - pos[0] > 25:
            continue
        s = ["*"] * L
        for p in pos:
            s[p] = str(int(pool_best[p]))
        s = "".join(s)
        st = ST.stats(s, pop0, f0)
        if st["count"] >= 3:
            candidates.append((st["avg_fitness"] / st["pop_avg_fitness"], s))
    candidates.sort(reverse=True)
    chosen = [candidates[0][1], candidates[len(candidates) // 2][1], candidates[-1][1]]
    schemas = []
    for s in chosen:
        info = ST.predicted_next_count(s, pop0, f0, 0.9, 1.0 / L)
        schemas.append({"schema": s, "order": ST.order(s), "defining_length": ST.defining_length(s),
                        "generation0": {k: round(float(v), 4) for k, v in info.items()},
                        "trace_mean_over_100_runs": ST.trace_schema(s, ga_schema, 8, runs=100)})
    summary["schema_analysis"] = {"note": "elitism disabled; theorem gives expectation lower bound; observed values averaged over 100 runs",
                                  "length": L, "schemas": schemas}
    (OUT / "results.json").write_text(json.dumps(summary, default=tolist), encoding="utf-8")
    print("GA best mean", summary["ga"]["best_fitness_mean"], "+-", summary["ga"]["best_fitness_std"], "max", summary["ga"]["best_fitness_max"])
    print("greedy", greedy_f, "random", summary["baselines"]["random_search_same_budget"], "DE", summary["differential_evolution"]["best_fitness_mean"])
    print("best XI", summary["ga"]["best_xi"], summary["ga"]["best_xi_size"])
    for s in schemas:
        print(s["schema"][:48], "o=", s["order"], "d=", s["defining_length"], s["trace_mean_over_100_runs"][0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
