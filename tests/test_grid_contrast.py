import unittest

import numpy as np

from normal_parts.grid_contrast import elongated, signals
from normal_parts.grid_contrast_results import extend


class GridContrast(unittest.TestCase):
    color = (np.arange(3), np.array([107, 170]))

    def test_unusual_and_weak(self):
        im = np.full((30, 30, 3), 30, "B")
        im[5:10, 5:10] = [50, 50, 24]
        im[15:20, 5:10] = [25, 55, 80]
        im[5:10, 20:25] = [30, 155, 220]
        unusual, weak = signals(im, self.color)
        self.assertTrue(unusual[7, 7])
        self.assertEqual(weak[17, 7], 625)
        self.assertFalse(unusual[7, 22])
        self.assertEqual(weak[7, 22], 0)

    def test_orientation(self):
        im = np.full((50, 50, 3), 30, "B")
        im[10:40, 24:27] = [25, 55, 80]
        im[23:26, 9:13] = [25, 55, 80]
        weights = np.zeros((50, 50), "f")
        weights[10:40, 25] = 1
        m = elongated(im, weights, self.color)
        self.assertTrue(m[14, 25])
        self.assertFalse(m[24, 11])
        self.assertFalse(elongated(im, weights * 0, self.color).any())

    def test_replay(self):
        base = {"k": (10, [[5, 18]])}
        rec = {"limits": [5, 8], "images": {"k": ["density", 9, 10, [[5, 9], [7, 10]]]}}
        self.assertEqual(extend(base, rec)["k"][1][-1], [5, 18])
        self.assertEqual(extend({"k": (10, [[0, 0]])}, rec)["k"][1][-1], [7, 10])
        rec["images"]["k"][0] = "shape"
        self.assertEqual(extend(base, rec)["k"][1][-1], [7, 10])
        for i, v in enumerate(["unknown", 5, 12, [[0, 5], [9, 7]]]):
            row = rec["images"]["k"].copy()
            row[i] = v
            with self.assertRaises(ValueError):
                extend(base, {**rec, "images": {"k": row}})
