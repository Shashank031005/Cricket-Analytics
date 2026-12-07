import random
import unittest
from itertools import combinations

from src.mining.frequent_itemsets import rules
from src.mining.frequent_itemsets.registry import ALGORITHMS

TEXTBOOK = [{"I1", "I2", "I5"}, {"I2", "I4"}, {"I2", "I3"}, {"I1", "I2", "I4"}, {"I1", "I3"}, {"I2", "I3"},
            {"I1", "I3"}, {"I1", "I2", "I3", "I5"}, {"I1", "I2", "I3"}]


def brute(transactions, count):
    items = sorted({i for t in transactions for i in t})
    out = {}
    for r in range(1, len(items) + 1):
        for c in combinations(items, r):
            n = sum(1 for t in transactions if set(c) <= t)
            if n >= count:
                out[frozenset(c)] = n
    return out


def run(name, tx, sup):
    fn = ALGORITHMS[name]
    return fn(tx, sup, interval=3)[0] if name == "dic" else fn(tx, sup)[0]


class TestAlgorithms(unittest.TestCase):
    def test_textbook_known_count(self):
        self.assertEqual(len(brute(TEXTBOOK, 2)), 13)
        for name in ALGORITHMS:
            self.assertEqual(run(name, TEXTBOOK, 2 / 9), brute(TEXTBOOK, 2), name)

    def test_random_data_matches_bruteforce(self):
        rng = random.Random(7)
        tx = [frozenset(rng.sample("abcdefgh", rng.randint(1, 5))) for _ in range(60)]
        for sup in (0.1, 0.25, 0.5):
            ref = brute(tx, -(-int(sup * 60 * 1000) // 1000))
            for name in ALGORITHMS:
                self.assertEqual(run(name, tx, sup), ref, f"{name} @ {sup}")

    def test_empty_and_high_support(self):
        for name in ALGORITHMS:
            self.assertEqual(run(name, TEXTBOOK, 1.0), {})

    def test_rules_metrics(self):
        freq = brute(TEXTBOOK, 2)
        rs = rules.association_rules(freq, len(TEXTBOOK), 0.5)
        r = next(x for x in rs if x["antecedent"] == ["I5"] and x["consequent"] == ["I1"])
        self.assertAlmostEqual(r["confidence"], 1.0)
        self.assertAlmostEqual(r["lift"], round(1.0 / (6 / 9), 4))
        self.assertAlmostEqual(r["support"], round(2 / 9, 5))

    def test_closed_and_maximal(self):
        freq = brute(TEXTBOOK, 2)
        closed, maximal = rules.closed_itemsets(freq), rules.maximal_itemsets(freq)
        self.assertTrue(set(maximal) <= set(closed) <= set(freq))
        self.assertIn(frozenset({"I1", "I2", "I3"}), maximal)


if __name__ == "__main__":
    unittest.main()
