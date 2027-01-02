import itertools
import unittest

import numpy as np

from normal_parts.shared_grid_bound import ceiling


class GridBoundTests(unittest.TestCase):
    def test_exact_against_all_subsets(self):
        rng = np.random.default_rng(42)
        masks = np.array(list(itertools.product([0, 1], repeat=8)))
        for _ in range(50):
            area = rng.integers(1, 100, 8)
            hit = rng.integers(0, area + 1)
            best = (200 * (masks @ hit) / (hit.sum() + masks @ area)).max()
            self.assertAlmostEqual(ceiling(hit, area), best)

    def test_single_tiny_defect(self):
        self.assertAlmostEqual(ceiling(np.array([1, 0]), np.array([99, 101])), 2.0)

    def test_perfect_and_empty(self):
        self.assertEqual(ceiling(np.array([2, 0]), np.array([2, 4])), 100.0)
        self.assertEqual(ceiling(np.zeros(2), np.ones(2)), 0.0)
