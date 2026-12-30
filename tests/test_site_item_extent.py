import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from normal_parts import site_item_extent as extent


class ItemExtentTests(unittest.TestCase):
    def test_only_small_nonempty_warnings(self):
        self.assertFalse(extent.eligible(0, 20))
        self.assertTrue(extent.eligible(199, 20))
        self.assertFalse(extent.eligible(200, 20))

    def test_compress_before_neighborhood_average(self):
        x = np.full((1, 1, 26, 26), -10, "f")
        x[0, 0, 13, 13] = 99
        x[0, 0, 1, 1] = 1000
        y = extent.pooled(x, True)
        self.assertAlmostEqual(float(y.max()), np.log(100) / 9, places=6)
        self.assertEqual(y[0, 0, 1, 1], 0)
        self.assertEqual(x[0, 0, 13, 13], 99)

    def test_original_tone_path_still_blurs_signed_values(self):
        raw = np.random.default_rng(42).standard_normal((2, 3, 26, 26)).astype("f")
        expected = np.stack(
            [cv.blur(x, (3, 3)) for x in raw.reshape(-1, 26, 26)]
        ).reshape(raw.shape)
        expected[..., ~extent.density.INTERIOR] = 0
        with patch.object(extent.tone, "patch_scores", return_value=raw):
            actual = extent.tone.predict(None, raw, 42)
        np.testing.assert_array_equal(actual, expected)

    def test_scale_recovers_width_of_gaussian(self):
        y, x = np.indices((26, 26))
        peak = np.exp(-((y - 12) ** 2 + (x - 12) ** 2) / 8)
        self.assertAlmostEqual(extent.correlation_scale(peak[None, None]), 2, places=3)
        self.assertEqual(extent.correlation_scale(np.zeros_like(peak)), 0)

    def test_only_connected_peak_counts(self):
        field = np.zeros((2, 26, 26), "f")
        self.assertEqual(extent.footprint(field), 0)
        field[0, 12:14, 12:14] = 2
        field[0, 2:7, 2:7] = 1.5
        field[1] = 1.8
        self.assertEqual(extent.footprint(field), 4)
        self.assertIs(extent.contour(field, 3, 1), field)
        blurred = extent.contour(field, 4, 1)
        self.assertLess(blurred[0, 12, 12], 2)
        np.testing.assert_array_equal(field[1], blurred[1])
        self.assertEqual(field[0, 12, 12], 2)
