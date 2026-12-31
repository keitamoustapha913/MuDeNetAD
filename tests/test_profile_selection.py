import unittest

import numpy as np
from scipy.spatial.distance import cdist

from profile_selection import agreement, select, separation


class SelectionTest(unittest.TestCase):
    def test_permutation_and_independent_partitions(self):
        x = np.array([0, 0, 1, 1])
        self.assertEqual(agreement(x, 1 - x), 1.0)
        self.assertAlmostEqual(agreement(x, np.array([0, 1, 0, 1])), -0.5)
        with self.assertRaises(ValueError):
            agreement(x, x[:2])

    def test_silhouette_excludes_self_and_ignores_singletons(self):
        x = np.array([[0], [2], [10]], float)
        self.assertAlmostEqual(
            separation(cdist(x, x), np.array([0, 0, 1])), (0.8 + 0.75) / 3
        )

    def test_repeated_discovery(self):
        x = np.random.default_rng(42).standard_normal((12, 20, 5)).astype("f") * 0.01
        x[:, 10:] += 2
        maps, scores = select(x, x, range(2, 5))
        self.assertEqual(max(scores, key=lambda k: scores[k]["separation"]), 2)
        self.assertEqual(scores[2]["agreement"], 1.0)
        self.assertEqual(len(np.unique(maps[2])), 2)
