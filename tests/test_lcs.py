import unittest

from src.mining.lcs import environment as E
from src.mining.lcs.classifier_system import BucketBrigadeLCS, Classifier
from src.mining.lcs.xcs import XCS, XCSClassifier


class FakeTable:
    def reward(self, state, action):
        return 100.0 if action == 1 else 0.0


class TestEnvironment(unittest.TestCase):
    def test_encode_bits(self):
        self.assertEqual(E.encode(5.0, 8, "powerplay", 0.0), "00" + "10" + "00" + "01")
        self.assertEqual(len(E.encode(15.0, 2, "death", -3.0)), E.BITS)

    def test_behavior_classes(self):
        self.assertEqual(E.behavior(12, 0), 0)
        self.assertEqual(E.behavior(7, 0), 1)
        self.assertEqual(E.behavior(3, 0), 2)
        self.assertEqual(E.behavior(12, 1), 3)


class TestBucketBrigade(unittest.TestCase):
    def test_bid_payment_moves_strength_to_previous_winner(self):
        lcs = BucketBrigadeLCS(seed=1, life_tax=0.0, bid_tax=0.0, bid_noise=0.0)
        a = Classifier("0000", 1, 200.0)
        b = Classifier("1111", 1, 200.0)
        lcs.population = [a, b]
        trace = []
        lcs.run_episode(["0000", "1111"], FakeTable(), trace)
        bid_b = trace[1]["winner"]["bid"]
        self.assertAlmostEqual(trace[1]["paid_to_previous"]["amount"], bid_b)
        self.assertAlmostEqual(a.strength, 200.0 - trace[0]["winner"]["bid"] + 100.0 + bid_b, places=1)
        self.assertAlmostEqual(b.strength, 200.0 - bid_b + 100.0, places=1)

    def test_covering_creates_matching_rule(self):
        lcs = BucketBrigadeLCS(seed=2)
        ms = lcs.match_set("10101010")
        self.assertEqual(len(ms), 1)
        self.assertTrue(ms[0].matches("10101010"))


class TestXCS(unittest.TestCase):
    def test_covering_gives_all_actions(self):
        x = XCS(seed=3)
        ms = x.match_set("01010101")
        self.assertEqual({c.action for c in ms}, {0, 1, 2, 3})

    def test_learns_rewarded_action(self):
        x = XCS(seed=4, p_explore=0.5)
        for _ in range(400):
            x.step("00110011", FakeTable())
        self.assertEqual(x.decide("00110011"), 1)

    def test_prediction_update_moves_toward_reward(self):
        x = XCS(seed=5)
        c = XCSClassifier("####", 0, 10.0, 0.0, 10.0, 0)
        x.update([c], 100.0)
        self.assertAlmostEqual(c.p, 100.0)
        x.update([c], 0.0)
        self.assertAlmostEqual(c.p, 50.0)


if __name__ == "__main__":
    unittest.main()
