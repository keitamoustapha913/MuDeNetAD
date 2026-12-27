import unittest

import numpy as np

from normal_parts.site_assort import choose, fit, measure
from normal_parts.site_assort_results import apply


class AssortTest(unittest.TestCase):
    def test_isolated_shortage(self):
        self.assertEqual(choose([1, 3], [80, 40], 100), 1)
        self.assertIsNone(choose([1, 3], [80, 40], 101))
        self.assertIsNone(choose([3, 3], [80, 40], 0))
        self.assertIsNone(choose([1, 2], [80, 40], 0))

    def test_lost_mixture(self):
        x = np.ones((8, 8, 8, 3), "f") * 50
        x[:, :, :4, 0] = 200
        mask = np.ones((8, 8), bool)
        model = fit(x, mask, 42, steps=20)
        query = x[:3].copy()
        query[2, :, :, 0] = 200
        v = measure(model, query, mask, 1)
        self.assertAlmostEqual(v[0, 0], 1)
        self.assertGreater(v[1, 0], 2)

    def test_consensus_and_matching(self):
        old = {"p": {"k": [100, 1, 1]}}
        score = {"42": [[4]], "7": [[1]]}
        r = {"keys": ["k"], "scores": [score], "images": {"k": {"0": [90, 110]}}}
        self.assertEqual(apply(old, {"p": r}), old)
        score["7"] = [[3]]
        self.assertEqual(apply(old, {"p": r})["p"]["k"], [100, 90, 110])
        r["keys"] = ["other"]
        with self.assertRaises(ValueError):
            apply(old, {"p": r})
