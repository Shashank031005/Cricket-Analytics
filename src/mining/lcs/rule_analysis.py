import numpy as np

from src.mining.lcs.environment import ACTIONS


def describe_condition(cond):
    names = ["RRR", "WktsLeft", "Phase", "RateGap"]
    out = []
    for i, n in enumerate(names):
        seg = cond[2 * i:2 * i + 2]
        out.append(f"{n}={'*' if seg == '##' else seg}")
    return " ".join(out)


def top_rules_bb(lcs, k=10):
    pop = sorted(lcs.population, key=lambda c: -c.strength)[:k]
    return [{"condition": c.cond, "meaning": describe_condition(c.cond), "action": ACTIONS[c.action],
             "strength": round(c.strength, 1), "specificity": round(c.specificity(), 2), "experience": c.experience} for c in pop]


def top_rules_xcs(xcs, k=10):
    pop = sorted([c for c in xcs.population if c.exp >= 5], key=lambda c: (-c.F * c.num))[:k]
    return [{"condition": c.cond, "meaning": describe_condition(c.cond), "action": ACTIONS[c.action], "prediction": round(c.p, 1),
             "error": round(c.eps, 1), "fitness": round(c.F, 3), "numerosity": c.num, "experience": c.exp,
             "specificity": round(c.specificity(), 2)} for c in pop]


def population_stats(pop_specificities, numerosities=None):
    s = np.array(pop_specificities)
    return {"size": int(len(s)), "mean_specificity": round(float(s.mean()), 3) if len(s) else None}
