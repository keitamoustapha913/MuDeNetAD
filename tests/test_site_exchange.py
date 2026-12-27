import unittest

import numpy as np

from normal_parts.site_exchange import outline, pair, shifts
from normal_parts.site_exchange_results import apply


class ExchangeTest(unittest.TestCase):
    def test_scales_use_only_normal_examples(self):
        x = np.array([0.1, 0.2, 0.3, 0.4, 0.9])[:, None, None]
        np.testing.assert_allclose(shifts(x, 3).flatten(), [2, 7])
        np.testing.assert_allclose(shifts(x[:4], 3), shifts(x, 3)[:1])

    def test_both_starts_both_directions_same_pair(self):
        a = np.array([[20, 4, 0], [2, 30, 0], [0, 2, 40]], float)
        self.assertEqual(pair([a, a]), (1, 0))
        b = a.copy()
        b[0, 1] = 1
        self.assertIsNone(pair([a, b]))
        b[0, 1] = 3
        self.assertIsNone(pair([a, b]))
        self.assertEqual(pair([a, b], "both"), (1, 0))
        self.assertIsNone(pair([a, a.T]))
        with self.assertRaises(ValueError):
            pair([a])

    def test_footprint(self):
        a = np.zeros((9, 9), bool)
        a[2, 2] = True
        self.assertEqual(outline([a, a[::-1]], 0, 1).sum(), 18)

    def test_never_shrink(self):
        rows = {"n": {"a": [50, 20, 40], "b": [20, 0, 10]}}
        m = [[0, 2], [5, 0]]
        r = {
            "keys": ["a", "b"],
            "scores": {"42": [m, m], "7": [m, m]},
            "rows": {"a": {"1,0": [25, 30]}, "b": {"1,0": [0, 30]}},
        }
        self.assertEqual(
            apply(rows, {"n": r})["n"], {"a": [50, 20, 40], "b": [20, 0, 30]}
        )
        r["keys"] = ["a", "a"]
        with self.assertRaises(ValueError):
            apply(rows, {"n": r})
