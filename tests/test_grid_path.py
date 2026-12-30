import unittest

import numpy as np

from normal_parts.grid_path import draw, fit_axis, scores, trace
from normal_parts.grid_path_results import extend


class GridPath(unittest.TestCase):
    def test_follow(self):
        strip = np.zeros((2, 54, 42, 3), "B")
        for x in range(3, 33):
            y = 26 + max(0, (x - 8) // 2)
            strip[0, y - 1 : y + 2, x] = [30, 60, 100]
            strip[1, 25:28, x] = [30, 60, 100]
        p, m = trace(strip, 17)
        self.assertTrue((abs(np.diff(p, axis=1)) <= 1).all())
        self.assertGreater(p[0, -1], 10)
        self.assertTrue((p[1] == 0).all())
        self.assertTrue((m > 0.9).all())

    def test_expected_axis(self):
        x = np.arange(100)[:, None] % 3 - 1
        p = np.repeat(x, 30, axis=1)
        ones = np.ones(len(p))
        data = ([], p, ones, x, ones * 0.7, ones * 0.3)
        weights = fit_axis(data)
        delta, curve, _ = scores(data, weights)
        self.assertLess(delta.max(), 0.1)
        self.assertEqual(curve.max(), 0)
        self.assertIsNone(fit_axis(([], p, ones * 0, x, None, None)))

    def test_projection(self):
        a, b = draw(np.zeros(30), np.eye(2, 3), [0, 0.25], (54, 42))
        self.assertTrue(a[26, 20])
        self.assertFalse(a[31, 20])
        self.assertTrue(b[31, 20])

    def test_replay(self):
        base = {"k": (10, [[5, 18]])}
        rec = {"limits": [2, 3], "images": {"k": [1, 4, 10, [[5, 9], [7, 10]]]}}
        self.assertEqual(extend(base, rec)["k"][1][-1], [7, 10])
        self.assertEqual(extend(base, None)["k"][1][-1], [5, 18])
        for i, v in enumerate([float("nan"), 3, 12, [[0, 5], [9, 7]]]):
            row = rec["images"]["k"].copy()
            row[i] = v
            with self.assertRaises(ValueError):
                extend(base, {**rec, "images": {"k": row}})
