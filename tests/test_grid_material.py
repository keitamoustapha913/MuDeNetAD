import unittest

import numpy as np

from normal_parts.grid_material import bins, outline, separation
from normal_parts.grid_material_results import extend


class GridMaterial(unittest.TestCase):
    def test_histogram(self):
        im = np.array([[[0, 0, 3], [0, 0, 4], [255, 255, 255]]], np.uint8)
        np.testing.assert_array_equal(bins(im), [[0, 1, 64**3 - 1]])

    def test_near_and_far(self):
        body = np.zeros((56, 60), bool)
        body[22:35, 10:31] = True
        spot = np.zeros_like(body)
        spot[25:31, 15:21] = True
        self.assertLess(
            separation(body, spot).max(), separation(body, np.roll(spot, 30, 1)).min()
        )

    def test_growth(self):
        im = np.full((50, 50, 3), 30, np.uint8)
        im[10:20, 10:20] = 100
        im[25:36, 30:40] = [10, 180, 240]
        z = np.zeros(im.shape[:2], np.float32)
        self.assertFalse(outline(im, z).any())
        z[12:15, 12:15] = 20
        m = outline(im, z)
        self.assertTrue(m[18, 18])
        self.assertFalse(m[26, 32])
        self.assertFalse(m[0, 0])

    def test_replay(self):
        base = {"k": (50, [[0, 0]])}
        rec = {
            "examples": [20, 18],
            "limit": 12,
            "images": {"k": [20, 0.93, 50, [[15, 20], [40, 70]]]},
        }
        self.assertEqual(extend(base, rec)["k"][1][-1], [40, 70])
        rec["images"]["k"][1] = 0.4
        self.assertEqual(extend(base, rec)["k"][1][-1], [15, 20])
        for i, v in [(0, 12), (1, float("nan")), (2, 40), (3, [[51, 70], [1, 1]])]:
            row = rec["images"]["k"].copy()
            row[i] = v
            with self.assertRaises(ValueError):
                extend(base, {**rec, "images": {"k": row}})
