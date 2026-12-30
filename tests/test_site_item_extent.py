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
