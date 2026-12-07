import numpy as np


class GeneticAlgorithm:
    def __init__(self, fitness, n_genes, pop_size=60, crossover_rate=0.9, mutation_rate=None, elitism=0,
                 init_density=0.25, seed=42):
        self.fitness, self.L, self.N = fitness, n_genes, pop_size
        self.pc = crossover_rate
        self.pm = mutation_rate if mutation_rate is not None else 1.0 / n_genes
        self.elitism, self.density = elitism, init_density
        self.rng = np.random.default_rng(seed)

    def init_population(self):
        return (self.rng.random((self.N, self.L)) < self.density).astype(np.int8)

    def evaluate(self, pop):
        return np.array([self.fitness(c) for c in pop], dtype=float)

    def roulette(self, fit, n):
        total = fit.sum()
        probs = fit / total if total > 0 else np.full(len(fit), 1 / len(fit))
        return self.rng.choice(len(fit), size=n, p=probs)

    def crossover(self, pool):
        out, points = pool.copy(), []
        for i in range(0, self.N - 1, 2):
            if self.rng.random() < self.pc:
                cut = int(self.rng.integers(1, self.L))
                out[i, cut:], out[i + 1, cut:] = pool[i + 1, cut:].copy(), pool[i, cut:].copy()
                points.append((i, i + 1, cut))
        return out, points

    def mutate(self, pop):
        flips = self.rng.random(pop.shape) < self.pm
        return np.where(flips, 1 - pop, pop).astype(np.int8), int(flips.sum())

    def diversity(self, pop):
        p = pop.mean(0)
        return float((2 * p * (1 - p)).mean() * 2)

    def step(self, pop, fit, record=False):
        parents = self.roulette(fit, self.N)
        pool = pop[parents]
        after_x, points = self.crossover(pool)
        after_m, n_flips = self.mutate(after_x)
        if self.elitism:
            best = np.argsort(fit)[-self.elitism:]
            after_m[:self.elitism] = pop[best]
        info = {"parents": parents.tolist(), "pool": pool, "after_crossover": after_x, "crossover_points": points,
                "after_mutation": after_m, "bit_flips": n_flips} if record else None
        return after_m, info

    def run(self, generations, record_first=0, keep_populations=False):
        pop = self.init_population()
        fit = self.evaluate(pop)
        history, traces, pops = [], [], [pop.copy()] if keep_populations else []
        evals = len(pop)
        for g in range(generations + 1):
            i = int(fit.argmax())
            history.append({"generation": g, "best": float(fit.max()), "mean": float(fit.mean()), "worst": float(fit.min()),
                            "diversity": self.diversity(pop), "best_chromosome": pop[i].tolist()})
            if g == generations:
                break
            new, info = self.step(pop, fit, record=g < record_first)
            if info is not None:
                info["generation"], info["fitness_before"] = g, fit.copy()
                info["population_before"] = pop.copy()
                traces.append(info)
            pop, fit = new, self.evaluate(new)
            evals += len(pop)
            if keep_populations:
                pops.append(pop.copy())
        best_i = int(fit.argmax())
        return {"history": history, "final_population": pop, "final_fitness": fit, "best": pop[best_i].copy(),
                "best_fitness": float(fit.max()), "traces": traces, "populations": pops, "evaluations": evals}
