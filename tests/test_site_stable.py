import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from normal_parts.peak_set import Population
from normal_parts.site_beacon import crops
from normal_parts.site_stable import canonical, edges, targets
from normal_parts.site_stable_check import comparison


class StableTests(unittest.TestCase):
    def test_equal_lengths_stay_together_at_cutoff(self):
        dx = np.array([[15] * 8 + [12, 16]], dtype="f")
        dy = np.array([[0] * 8 + [9, 0]], dtype="f")
        with patch("normal_parts.site_stable.derivatives", return_value=(dx, dy)):
            _, x, y, u, v = edges(None)
        np.testing.assert_array_equal(x, [9])
        np.testing.assert_array_equal(y, [0])
        np.testing.assert_array_equal(u, [1])
        np.testing.assert_array_equal(v, [0])

    def test_high_contrast_and_empty_images(self):
        im = np.zeros((100, 120, 3), "B")
        self.assertEqual(len(edges(im)[1]), 0)
        im[:, 60:] = 255
        _, x, _, u, v = edges(im)
        self.assertGreater(len(x), 0)
        np.testing.assert_allclose(u * u + v * v, 1)

    def test_crop_and_target_ignore_order(self):
        rng = np.random.default_rng(42)
        images = rng.integers(0, 256, (3, 100, 100, 3), dtype="B")
        p = np.array([[[22, 14], [12, 14], [65, 75], [35, 43]]] * 3)
        q = np.stack([rng.permutation(x) for x in p])
        np.testing.assert_array_equal(canonical(p), canonical(q))
        a, b = [crops(images, canonical(t), 8, 42, 16) for t in (p, q)]
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_compare_restores_optimization_on_failure(self):
        initial = cv.useOptimized()
        with (
            patch("normal_parts.site_stable_check.peaks_at", side_effect=ValueError),
            self.assertRaises(ValueError),
        ):
            comparison([], Population(5, 4, 0, 0), None)
        self.assertEqual(initial, cv.useOptimized())

    def test_stable_across_backends(self):
        previous = cv.useOptimized()
        im = np.random.default_rng(16).integers(0, 256, (2, 180, 180, 3), dtype="B")
        pop = Population(5, 4, 0, 0)
        try:
            cv.setUseOptimized(True)
            a = targets(im, pop)
            cv.setUseOptimized(False)
            np.testing.assert_array_equal(a, targets(im, pop))
        finally:
            cv.setUseOptimized(previous)

    def test_historical_center_differences(self):
        from normal_parts.extent_mass_results import read

        saved = read("site_votes")
        a, b = [np.array(saved[name]) for name in ("earlier", "later")]
        self.assertEqual(np.any(a != b, (1, 2)).sum(), 7)
        self.assertEqual(np.any(canonical(a) != canonical(b), (1, 2)).sum(), 1)
        self.assertEqual(np.abs(canonical(a) - canonical(b)).max(), 2)
