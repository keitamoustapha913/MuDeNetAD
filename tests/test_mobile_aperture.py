import unittest

import cv2 as cv
import numpy as np

from normal_parts.mobile_aperture import bounds, observe, outer, paint, select, windows
from normal_parts.mobile_aperture_results import extend


class Aperture(unittest.TestCase):
    def test_find_hole_and_ignore_outside(self):
        im = np.full((180, 180), 40, "B")
        cv.circle(im, (90, 90), 31, 170, -1)
        cv.circle(im, (90, 90), 15, 40, -1)
        roi = np.ones_like(im, bool)
        (row,) = observe(im, roi)
        self.assertLessEqual(abs(row[0] - 15), 2)
        self.assertLessEqual(abs(outer(row[0], row[-1]) - 31), 2)
        self.assertEqual(observe(im, ~roi), [])

    def test_scale_and_support(self):
        lo, hi = bounds([(r,) for r in [12, 13, 14, 15, 16]])
        self.assertIsNone(select([(lo, 7), (14, 99)], lo, hi, 7))
        self.assertEqual(select([(lo, 8), (hi, 11)], lo, hi, 7), (hi, 11))

    def test_ray_order_and_windows(self):
        row = (2, 0, 10, 10, None)
        mask = paint((21, 21), row, np.array([8, 5, 4, 3]))
        self.assertFalse(mask[10, 10])
        self.assertTrue(mask[10, 17])
        self.assertFalse(mask[10, 3])
        self.assertTrue(mask[15, 10])
        self.assertFalse(mask[5, 10])
        z = np.arange(100).reshape(20, 5)
        np.testing.assert_array_equal(windows(z)[:, :, 6], z.T)

    def test_seed_selection_and_nesting(self):
        base = {"a": (100, [[0, 0]])}
        pairs = [[40, 45], [44, 50], [49, 53], [51, 54]]
        rec = {
            "examples": 50,
            "bounds": [10, 18],
            "limit": 12,
            "images": {"a": [20, 25, 30, [True, False], 100, pairs]},
        }
        self.assertEqual(extend(base, rec, 42)["a"][1][-1], [44, 50])
        self.assertEqual(extend(base, rec, 7)["a"][1][-1], [51, 54])
        pairs[1] = [39, 50]
        with self.assertRaises(ValueError):
            extend(base, rec, 7)
