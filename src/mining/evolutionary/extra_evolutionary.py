import numpy as np


def differential_evolution(fitness, n_genes, decode, pop_size=40, generations=90, F=0.6, CR=0.8, seed=42):
    rng = np.random.default_rng(seed)
    pop = rng.random((pop_size, n_genes))
    fit = np.array([fitness(decode(v)) for v in pop])
    history, evals = [], pop_size
    for g in range(generations + 1):
        history.append({"generation": g, "best": float(fit.max()), "mean": float(fit.mean()), "evaluations": evals})
        if g == generations:
            break
        for i in range(pop_size):
            a, b, c = rng.choice([j for j in range(pop_size) if j != i], 3, replace=False)
            mutant = np.clip(pop[a] + F * (pop[b] - pop[c]), 0, 1)
            cross = rng.random(n_genes) < CR
            cross[rng.integers(n_genes)] = True
            trial = np.where(cross, mutant, pop[i])
            f = fitness(decode(trial))
            evals += 1
            if f >= fit[i]:
                pop[i], fit[i] = trial, f
    best = int(fit.argmax())
    return {"best": decode(pop[best]), "best_fitness": float(fit.max()), "history": history, "evaluations": evals}


def random_search(fitness, n_genes, k, budget, seed=42):
    rng = np.random.default_rng(seed)
    best, best_f, curve = None, -np.inf, []
    for e in range(budget):
        c = np.zeros(n_genes, np.int8)
        c[rng.choice(n_genes, k, replace=False)] = 1
        f = fitness(c)
        if f > best_f:
            best, best_f = c, f
        curve.append(best_f)
    return {"best": best, "best_fitness": float(best_f), "curve": curve}
