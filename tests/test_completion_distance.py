import unittest

import numpy as np

from completion_distance import analyze


class DistanceTest(unittest.TestCase):
    def test_isolated_and_attached_missing_pixels(self):
        prior = np.zeros((80, 80), bool)
        prior[40, 40] = True
        truth = prior.copy()
        truth[40, [41, 42, 43, 48, 56, 60]] = True
        counts, gains = analyze(prior, truth)
        self.assertEqual(counts.tolist(), [1, 2, 1, 1, 1, 0])
        self.assertAlmostEqual(gains[4], gains[1])
        self.assertAlmostEqual(gains[5], gains[1])
        self.assertAlmostEqual(gains[6], 75)

    def test_empty_is_not_reachable(self):
        counts, gains = analyze(np.zeros((10, 10), bool), np.eye(10, dtype=bool))
        self.assertEqual(counts[-1], 10)
        self.assertFalse(gains.any())
