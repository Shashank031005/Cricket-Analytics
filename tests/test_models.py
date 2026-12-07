import unittest

import numpy as np

from src.mining.classification.decision_tree import DecisionTree
from src.mining.classification.naive_bayes import NaiveBayes


class TestDecisionTree(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(600, 3))
        self.y = ((self.X[:, 0] > 0.2) & (self.X[:, 1] > -0.3)).astype(int)

    def test_all_criteria_learn(self):
        for crit in ("gini", "info_gain", "gain_ratio"):
            t = DecisionTree(crit, max_depth=4, min_samples_leaf=10).fit(self.X, self.y)
            self.assertGreater((t.predict(self.X) == self.y).mean(), 0.95, crit)

    def test_root_split_uses_informative_feature(self):
        t = DecisionTree("gini", max_depth=2, min_samples_leaf=10).fit(self.X, self.y)
        self.assertIn(t.nodes[0]["f"], (0, 1))
        self.assertEqual(int(np.argmin(t.feature_importances_)), 2)

    def test_pure_node_is_leaf(self):
        t = DecisionTree().fit(self.X, np.ones(len(self.X), int))
        self.assertTrue(t.nodes[0]["leaf"])

    def test_bad_criterion(self):
        with self.assertRaises(ValueError):
            DecisionTree("nope")


class TestNaiveBayes(unittest.TestCase):
    def test_laplace_avoids_zero_probability(self):
        X = np.array([[0.0]] * 20 + [[10.0]] * 20 + [[5.0]] * 2)
        y = np.array([0] * 20 + [1] * 20 + [0] * 2)
        smooth = NaiveBayes(alpha=1.0, n_bins=3).fit(X, y)
        probs = smooth.predict_proba(np.array([[5.0]]))
        self.assertTrue(np.isfinite(probs).all())
        self.assertAlmostEqual(float(probs.sum()), 1.0)

    def test_learns_signal(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 800)
        X = (y[:, None] * 2.0 + rng.normal(size=(800, 2)))
        self.assertGreater((NaiveBayes().fit(X, y).predict(X) == y).mean(), 0.85)


if __name__ == "__main__":
    unittest.main()
