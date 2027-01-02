import unittest

import numpy as np

from normal_parts.shared_dense_edge_rank import cutoffs, measure, review


class EdgeRankTest(unittest.TestCase):
    def test_increasing_score_transform(self):
        x = np.linspace(0, 1, 10001)
        np.testing.assert_allclose(cutoffs(x), [0.995, 0.999])
        np.testing.assert_allclose(cutoffs(x**2), cutoffs(x) ** 2)

    def test_adaptive_support(self):
        old = np.zeros((48, 48), bool)
        old[10:20, 10:20] = True
        depth = np.full(old.shape, 20.0)
        score = np.zeros_like(depth)
        score[18:25, 10:20] = 0.8
        bg = np.zeros_like(old)

        def run():
            return review(old, bg, depth, score, 12, (0.7, 0.9))

        self.assertIs(run(), old)
        bg[10:14] = True
        self.assertTrue(run()[22, 15])
        bg[10:17] = True
        self.assertFalse(run()[22, 15])
        score[18:25, 10:20] = 0.95
        self.assertTrue(run()[22, 15])

    def test_empty(self):
        old = np.zeros((32, 32), bool)
        self.assertIs(review(old, old, old, old, 1, (0, 1)), old)

    def test_totals_include_misses(self):
        a = np.array([True, False])
        b = np.array([False, False])
        self.assertEqual(measure([a, b], [a, a], [0, 1]), (1, 3))
