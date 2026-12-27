import unittest

import numpy as np

from normal_parts.site_scale import scans, standardize


class ScaleTest(unittest.TestCase):
    def test_equal_change_is_more_surprising_in_stable_region(self):
        ref = np.array([[-1.0, -5.0], [1.0, 5.0]])
        x = np.ones((1, 2))
        z = standardize(ref, x)
        self.assertGreater(z[0, 0], z[0, 1])
        np.testing.assert_array_equal(z, standardize(ref, np.vstack([x, 100 * x]))[:1])

    def test_constant_features(self):
        ref = np.ones((4, 16, 3), "f")
        np.testing.assert_array_equal(standardize(ref, ref), 0)
        with self.assertRaises(ValueError):
            standardize(ref[:1], ref)

    def test_scan_matches_valid_windows_even_at_edges(self):
        rng = np.random.default_rng(42)
        grid = rng.normal(size=(6, 9, 9)) - 5
        grid[0, -3:, -3:] = 1
        expected = []
        for k in (1, 3, 5):
            patches = np.lib.stride_tricks.sliding_window_view(
                grid, (k, k), axis=(1, 2)
            )
            expected.append(patches.mean((-1, -2)).max((1, 2)))
        np.testing.assert_allclose(scans(grid.reshape(6, -1)), np.stack(expected, 1))

    def test_ceiling_matches_exhaustive_selection(self):
        from itertools import product

        from normal_parts.site_scale_results import ceiling

        rows = [(20, 18, 21), (5, 1, 80), (50, 20, 20), (10, 0, 0), (3, 2, 7)]
        truth = sum(t for t, _, _ in rows)
        best = 0.0
        for flags in product((False, True), repeat=len(rows)):
            chosen = [row for row, keep in zip(rows, flags, strict=True) if keep]
            best = max(
                best,
                200
                * sum(h for _, h, _ in chosen)
                / (truth + sum(p for _, _, p in chosen)),
            )
        self.assertAlmostEqual(ceiling(rows), best)
