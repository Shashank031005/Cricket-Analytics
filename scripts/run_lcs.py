import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from config.settings import get_settings
from src.mining.lcs import environment as E
from src.mining.lcs import rule_analysis as RA
from src.mining.lcs.classifier_system import BucketBrigadeLCS
from src.mining.lcs.xcs import XCS

S = get_settings()
OUT = S.experiments_dir / "lcs"
SEEDS, DECISIONS, CHECK = 3, 10000, 1000


def train_bb(eps, table, train_w, test_w, test_table, seed, trace_first=False):
    lcs = BucketBrigadeLCS(seed=seed)
    rng = np.random.default_rng(seed)
    curve, steps, trace = [], 0, []
    while steps < DECISIONS:
        ep = eps[int(rng.integers(len(eps)))]
        tr = [] if (trace_first and steps == 0) else None
        lcs.run_episode(ep, table, tr)
        if tr is not None:
            trace = tr
        before = steps
        steps += len(ep)
        if steps // CHECK > before // CHECK:
            curve.append({"decisions": steps, "train": E.evaluate_policy(lcs.decide, table, train_w)["ratio"],
                          "test": E.evaluate_policy(lcs.decide, test_table, test_w)["ratio"], "population": len(lcs.population),
                          "mean_specificity": float(np.mean([c.specificity() for c in lcs.population]))})
    return lcs, curve, trace


def train_xcs(table, train_states, train_w, test_w, test_table, seed, trace_n=0):
    xcs = XCS(seed=seed)
    rng = np.random.default_rng(seed)
    curve, trace, rewards = [], [], []
    for t in range(1, DECISIONS + 1):
        s = train_states[int(rng.integers(len(train_states)))]
        rewards.append(xcs.step(s, table, trace if t <= trace_n else None))
        if t % CHECK == 0:
            curve.append({"decisions": t, "train": E.evaluate_policy(xcs.decide, table, train_w)["ratio"],
                          "test": E.evaluate_policy(xcs.decide, test_table, test_w)["ratio"],
                          "population": len(xcs.population), "numerosity": xcs._numerosity(),
                          "mean_specificity": float(np.mean([c.specificity() for c in xcs.population])),
                          "mean_reward_explore": float(np.mean(rewards[-CHECK:]))})
    return xcs, curve, trace


def main():
    tr = E.transitions("ipl")
    train, test = E.split_chases(tr)
    table, test_table = E.RewardTable(train), E.RewardTable(test)
    train_states, test_states = train.state.tolist(), test.state.tolist()
    train_w = dict(zip(*np.unique(train_states, return_counts=True)))
    test_w = dict(zip(*np.unique(test_states, return_counts=True)))
    eps = E.episodes(train)
    rng = np.random.default_rng(0)
    baselines = {"random_action": E.evaluate_policy(lambda s: int(rng.integers(4)), test_table, test_w)}
    for a, name in enumerate(E.ACTIONS):
        baselines[f"always_{name}"] = E.evaluate_policy(lambda s, a=a: a, test_table, test_w)
    baselines["train_table_best_action"] = E.evaluate_policy(lambda s: table.best(s)[0], test_table, test_w)
    bb_runs, xcs_runs = [], []
    for seed in range(SEEDS):
        lcs, curve, trace = train_bb(eps, table, train_w, test_w, test_table, seed, trace_first=(seed == 0))
        bb_runs.append({"seed": seed, "curve": curve, "final_test": curve[-1]["test"], "final_train": curve[-1]["train"],
                        "trace": trace if seed == 0 else None, "rules": RA.top_rules_bb(lcs) if seed == 0 else None,
                        "population": len(lcs.population)})
        xcs, curve, trace = train_xcs(table, train_states, train_w, test_w, test_table, seed, trace_n=3 if seed == 0 else 0)
        xcs_runs.append({"seed": seed, "curve": curve, "final_test": curve[-1]["test"], "final_train": curve[-1]["train"],
                         "trace": trace if seed == 0 else None, "rules": RA.top_rules_xcs(xcs) if seed == 0 else None,
                         "population": len(xcs.population), "numerosity": xcs._numerosity()})
        print(seed, "BB test", round(bb_runs[-1]["final_test"], 3), "XCS test", round(xcs_runs[-1]["final_test"], 3), flush=True)
    summ = lambda runs, k: {"mean": round(float(np.mean([r[k] for r in runs])), 4), "std": round(float(np.std([r[k] for r in runs])), 4)}
    result = {"environment": {"state_bits": E.BITS, "actions": E.ACTIONS, "transitions": int(len(tr)), "train_chases": int(train.uid.nunique()),
                              "test_chases": int(test.uid.nunique()), "distinct_states": int(tr.state.nunique()),
                              "reward": "1000 x smoothed empirical chase-success rate of (state, observed over behaviour) in training chases; 0 if unsupported (<5 cases)",
                              "behaviour_classes": "HighRisk: wicket lost in over; Aggressive: >=10 runs; PreserveWickets: <=5 runs; Accumulate: 6-9 runs",
                              "caveat": "associations in historical data, not causal strategy advice",
                              "supported_pairs_train": len(table.p), "supported_pairs_test": len(test_table.p)},
              "baselines_test_ratio_of_optimal": {k: v["ratio"] for k, v in baselines.items()}, "baselines_detail": baselines,
              "bucket_brigade": {"runs": bb_runs, "final_test": summ(bb_runs, "final_test"), "final_train": summ(bb_runs, "final_train"),
                                 "params": {"max_size": 300, "s0": 200, "c_bid": 0.1, "ga_period": 25, "life_tax": 0.002, "bid_tax": 0.01}},
              "xcs": {"runs": xcs_runs, "final_test": summ(xcs_runs, "final_test"), "final_train": summ(xcs_runs, "final_train"),
                      "params": {"N": 400, "beta": 0.2, "alpha": 0.1, "eps0": 25, "nu": 5, "theta_ga": 25, "chi": 0.8, "mu": 0.04}},
              "decisions": DECISIONS}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print({k: round(v, 3) for k, v in result["baselines_test_ratio_of_optimal"].items() if v is not None})
    print("BB", result["bucket_brigade"]["final_test"], "XCS", result["xcs"]["final_test"])
    print(xcs_runs[0]["rules"][:3])
    print(bb_runs[0]["trace"][:2])
    return 0


if __name__ == "__main__":
    sys.exit(main())
