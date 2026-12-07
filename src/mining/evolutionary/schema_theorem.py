import numpy as np


def parse(schema):
    return [None if c == "*" else int(c) for c in schema]


def order(schema):
    return sum(c != "*" for c in schema)


def defining_length(schema):
    pos = [i for i, c in enumerate(schema) if c != "*"]
    return pos[-1] - pos[0] if pos else 0


def matches(schema, pop):
    mask = np.ones(len(pop), bool)
    for i, c in enumerate(parse(schema)):
        if c is not None:
            mask &= pop[:, i] == c
    return mask


def stats(schema, pop, fit):
    m = matches(schema, pop)
    count = int(m.sum())
    return {"count": count, "avg_fitness": float(fit[m].mean()) if count else 0.0, "pop_avg_fitness": float(fit.mean())}


def crossover_survival_bound(schema, pc, length):
    return 1 - pc * defining_length(schema) / (length - 1)


def mutation_survival(schema, pm):
    return (1 - pm) ** order(schema)


def predicted_next_count(schema, pop, fit, pc, pm):
    s = stats(schema, pop, fit)
    if s["count"] == 0:
        return {"selection_expected": 0.0, "predicted": 0.0, **s}
    sel = s["count"] * s["avg_fitness"] / s["pop_avg_fitness"]
    surv = crossover_survival_bound(schema, pc, pop.shape[1])
    mut = mutation_survival(schema, pm)
    return {"selection_expected": sel, "crossover_survival_bound": surv, "mutation_survival": mut,
            "predicted": sel * surv * mut, **s}


def trace_schema(schema, ga, generations, runs=100, seed=0):
    L = ga.L
    rows = np.zeros((generations, 5))
    for r in range(runs):
        ga.rng = np.random.default_rng(seed + r)
        ga.elitism = 0
        res = ga.run(generations, record_first=generations, keep_populations=True)
        for t in range(generations):
            pop, fit = res["populations"][t], ga.evaluate(res["populations"][t])
            tr = res["traces"][t]
            pred = predicted_next_count(schema, pop, fit, ga.pc, ga.pm)
            rows[t] += [pred["count"], pred["selection_expected"], matches(schema, tr["pool"]).sum(),
                        pred["predicted"], matches(schema, res["populations"][t + 1]).sum()]
    rows /= runs
    return [{"generation": t, "m_t": round(r[0], 3), "expected_after_selection": round(r[1], 3),
             "observed_after_selection": round(r[2], 3), "predicted_next": round(r[3], 3), "observed_next": round(r[4], 3)}
            for t, r in enumerate(rows)]
