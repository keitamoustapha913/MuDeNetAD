import unittest

import numpy as np

from normal_parts.site_balance import choose, fit, halves, measure


class BalanceTest(unittest.TestCase):
    def test_swapped_positions_preserve_counts(self):
        rng = np.random.default_rng(42)
        mask = np.ones((12, 12), bool)
        x = rng.normal(0, 0.1, (96, 12, 12, 3)).astype("f")
        for im in x:
            row = int(rng.integers(3)) * 4
            im[row : row + 4, :, 0] += 3
        model = fit(x[:64], mask, 42, steps=80)
        changed = x[-1:].copy()
        changed[..., 0] = 0
        ratio, score, _ = measure(model, np.concatenate([x[64:], changed]), mask, 32)
        self.assertGreater(ratio, 2.0)
        self.assertGreater(score[0], 1.5)

    def test_shared_region_required(self):
        data = [
            {"42": [3, [[2, 2], [4, 4]]], "7": [3, [[0.8, 2], [2, 2]]]},
            {"42": [3, [[0.8, 2], [2, 2]]], "7": [3, [[2, 2], [1, 1]]]},
        ]
        np.testing.assert_array_equal(choose(data, ("42", "7"), 0, 2, 1), [-1, 0])
        np.testing.assert_array_equal(choose(data, ("42", "7"), 0, 4, 1), [-1, -1])

    def test_constant_property(self):
        x = np.ones((12, 8, 8, 3), "f")
        m = np.ones((8, 8), bool)
        model = fit(x, m, 42, steps=5)
        ratio, best, _ = measure(model, x, m, 8)
        self.assertAlmostEqual(ratio, 1.0, places=4)
        self.assertLess(best.max(), 0.01)

    def test_halves_cover_only_selected_cells(self):
        self.assertEqual(halves(np.eye(7, dtype=bool)).shape, (12, 7))

    def test_motion_checks_both_starts(self):
        item = {
            "42": [3, [[4, 4]]],
            "7": [3, [[4, 4]]],
            "stats": {"42": [0.025, 0.8], "7": [0.002, 0.7]},
        }
        self.assertEqual(choose([item], ("42", "7"), 0, 2, 1.5, True).item(), -1)
        item["stats"]["7"] = [0.02, 0.8]
        self.assertEqual(choose([item], ("42", "7"), 0, 2, 1.5, True).item(), 0)
