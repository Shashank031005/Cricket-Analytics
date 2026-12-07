import unittest

import numpy as np

from src.mining.evolutionary import schema_theorem as ST
from src.mining.evolutionary.extra_evolutionary import differential_evolution
from src.mining.evolutionary.genetic_algorithm import GeneticAlgorithm


def onemax(c):
    return float(np.sum(c)) + 1e-3


class TestSchema(unittest.TestCase):
    def test_order_and_defining_length(self):
        self.assertEqual(ST.order("1**0*1*"), 3)
        self.assertEqual(ST.defining_length("1**0*1*"), 5)
        self.assertEqual(ST.defining_length("***1***"), 0)

    def test_matching_and_stats(self):
        pop = np.array([[1, 0, 1, 1], [1, 1, 1, 0], [0, 0, 1, 1]])
        fit = np.array([3.0, 6.0, 3.0])
        self.assertEqual(ST.matches("1*1*", pop).tolist(), [True, True, False])
        s = ST.stats("1*1*", pop, fit)
        self.assertEqual((s["count"], s["avg_fitness"], s["pop_avg_fitness"]), (2, 4.5, 4.0))

    def test_prediction_formula(self):
        pop = np.array([[1, 0, 1, 1], [1, 1, 1, 0], [0, 0, 1, 1]])
        fit = np.array([3.0, 6.0, 3.0])
        p = ST.predicted_next_count("1*1*", pop, fit, pc=0.8, pm=0.01)
        expected = 2 * 4.5 / 4.0 * (1 - 0.8 * 2 / 3) * (0.99 ** 2)
        self.assertAlmostEqual(p["predicted"], expected)


class TestGA(unittest.TestCase):
    def test_crossover_keeps_length_and_genes(self):
        ga = GeneticAlgorithm(onemax, 10, 6, 1.0, seed=1)
        pool = ga.init_population()
        out, points = ga.crossover(pool)
        self.assertEqual(out.shape, pool.shape)
        i, j, cut = points[0]
        self.assertTrue((out[i, :cut] == pool[i, :cut]).all() and (out[i, cut:] == pool[j, cut:]).all())

    def test_roulette_prefers_fit(self):
        ga = GeneticAlgorithm(onemax, 5, 10, seed=2)
        picks = ga.roulette(np.array([1.0, 1.0, 98.0]), 2000)
        self.assertGreater((picks == 2).mean(), 0.9)

    def test_ga_solves_onemax(self):
        ga = GeneticAlgorithm(onemax, 20, 40, 0.9, elitism=1, init_density=0.5, seed=3)
        res = ga.run(60)
        self.assertGreaterEqual(res["best_fitness"], 19)
        self.assertGreaterEqual(res["history"][-1]["best"], res["history"][0]["best"])

    def test_de_solves_onemax(self):
        decode = lambda v: (v > 0.5).astype(int)
        res = differential_evolution(onemax, 15, decode, pop_size=30, generations=60, seed=4)
        self.assertGreaterEqual(res["best_fitness"], 14)


if __name__ == "__main__":
    unittest.main()
