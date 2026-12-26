import unittest

import numpy as np

from normal_parts.island_detail import adjacent, choose, profile, region, score
from normal_parts.island_detail_results import compare


class TestDetail(unittest.TestCase):
    def test_inferred_axis(self):
        target = np.zeros((12, 12, 3))
        target[:, 3:9, 0] = 1
        obs = target.copy()
        obs[4:6] = 0
        box = [60, 60, 120, 120, 0]
        for rotated in (False, True):
            a, b = (np.swapaxes(x, 0, 1) if rotated else x for x in (obs, target))
            values, cols, transpose = profile(a, b)
            self.assertEqual(transpose, rotated)
            self.assertGreater(score(values), 0)
            self.assertTrue(adjacent(values))
            poly = region(box, values, cols, transpose)
            lo, hi = poly.min(0), poly.max(0)
            np.testing.assert_allclose(lo, [40, 30] if rotated else [30, 40])
            np.testing.assert_allclose(hi, [60, 90] if rotated else [90, 60])
        self.assertIsNone(region(box, np.ones(12), np.arange(12), False))
        self.assertFalse(adjacent(np.array([1.0, 0.0, 1.0])))

    def test_overlap(self):
        a = np.array([True, True, False])
        b = np.array([True, False, False])
        masks = {"network_expand": b, "nearest_expand": a}
        self.assertIsNone(choose(masks))
        masks["network_expand"] = a
        self.assertIs(choose(masks), a)
        self.assertIsNone(choose(masks, "adjacent"))
        masks["nearest_local"] = b
        self.assertIs(choose(masks, "adjacent"), b)

    def test_audit(self):
        prior = {"x": [5, 1, 1]}
        base = {
            "layout": [1, 2, 2],
            "images": {"x": [5, {}]},
            "limits": {"network": 1, "nearest": 1},
        }
        self.assertEqual(compare(prior, base, base)["supported"], prior)
        bad = dict(base, images={"x": [5, {"supported": [1, 2]}]})
        with self.assertRaises(ValueError):
            compare(prior, base, bad)
