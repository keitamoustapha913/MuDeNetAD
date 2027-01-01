import unittest

import numpy as np

from context_census import deposit
from context_census_report import decisions, results, thresholds


class CountTests(unittest.TestCase):
    def test_equal_weight(self):
        field = np.zeros((80, 80), "f")
        for i, length in enumerate((0, 35, 65)):
            deposit(field, np.array([40, 40]), np.array([1.0, 0.0]), length, 12, 1)
            self.assertAlmostEqual(float(field.sum()), i + 1, places=5)

    def test_limits(self):
        valid = np.array([[[1.8, 3.8], [1.9, 3.9]], [[2.2, 4.2], [2.1, 4.1]]])
        low, half = thresholds(valid, np.array([2, 4]))
        np.testing.assert_allclose(half, [[1.5, 3.5], [1.5, 3.5]])
        self.assertFalse(decisions(low, low)["mean"].any())
        self.assertFalse(decisions(np.array([[2, 4], [1, 3]]), half)["stable"].any())
        with self.assertRaises(ValueError):
            thresholds(valid, np.array([1.3, 4]))

    def test_replay(self):
        self.assertEqual(len(list(results())), 192)

    def test_select_and_extend(self):
        from context_census_review import extensions, route

        values = [[3.0, 40.0, 8.0], [1.0, 25.0, 8.0]]
        self.assertEqual(route(values, 1.1, "matched_forward"), "space")
        self.assertEqual(route(values, 0.9, "matched_forward"), "matched_forward")
        parts = [
            (0, 40, 8, np.array([40.0, 30.0]), np.array([1.0, 0.0]), None),
            (0, 25, 8, np.array([40.0, 60.0]), np.array([1.0, 0.0]), None),
        ]
        out = extensions((100, 100), parts, np.array([[40.0, 8.0], [50.0, 8.0]]))
        self.assertTrue(out["matched_forward"][60, 65])
        self.assertFalse(out["matched_reverse"][60, 65])
        self.assertFalse(out["matched_forward"][30, 65])

    def test_prior_protection(self):
        from context_census_review import merge

        old = np.eye(10, dtype=bool)
        new = np.ones_like(old)
        self.assertIs(merge(old, (new, False)), old)
        self.assertIs(merge(old, (new, True)), new)
        self.assertIs(merge(new, (old, True)), new)
        self.assertIs(merge(old, None), old)

    def test_variants(self):
        from context_census_report import pairs
        from context_census_review_report import results as review

        self.assertEqual(len(list(pairs())), 144)
        self.assertEqual(len(list(review())), 384)

    def test_live(self):
        from context_census_review_report import final, prior, summary

        rows = list(final())
        self.assertEqual(len(rows), 16)
        for pair, seed, third, override, score, replaced in rows:
            before = summary(prior(pair, seed, third))
            self.assertEqual(score[0] - before[0], 11)
            self.assertEqual(score[1:3], before[1:3])
            self.assertEqual(score[5:7], before[5:7])
            self.assertGreater(score[3], before[3])
            self.assertGreater(score[7], before[7])
            self.assertEqual(len(replaced), int(override))
