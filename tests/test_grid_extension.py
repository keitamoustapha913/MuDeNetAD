import unittest

import numpy as np

from normal_parts.grid_extension import geometry, masks_for, score_batch, strength
from normal_parts.grid_extension_results import extend


class GridExtension(unittest.TestCase):
    def setUp(self):
        self.crop = np.zeros((27, 22, 3), "B")
        self.crop[13, 1:18] = [43, 70, 100]
        self.pose = np.eye(2, 3)

    def test_short(self):
        cut = self.crop.copy()
        cut[:, 8:] = 0
        support = strength(np.stack([self.crop, cut]))
        self.assertAlmostEqual(support[0], 1)
        self.assertLess(support[1], 0.5)
        straight, _, selected = masks_for(cut, self.pose, (54, 44))
        self.assertTrue(straight[26, 6])
        self.assertFalse(selected[26, 6])
        self.assertTrue(selected[26, 30])

    def test_bend(self):
        self.crop[:, 7:] = 0
        for i in range(7, 15):
            self.crop[13 + i - 6, i] = [43, 70, 100]
        straight, union, selected = masks_for(self.crop, self.pose, (54, 44))
        self.assertFalse(straight[38, 24])
        self.assertTrue(selected[38, 24])
        np.testing.assert_array_equal(selected, union)

    def test_no_extension(self):
        empty = np.zeros((57, 57), bool)
        self.assertIsNone(geometry((empty, empty, [])))
        self.assertEqual(score_batch(([], []), None), {})

    def test_empty_only(self):
        rec = {
            "examples": 50,
            "limit": 5,
            "images": {"k": [6, 10, [[5, 9], [6, 10], [7, 9]]]},
        }
        for prev, want in [([1, 20], [1, 20]), ([0, 5], [0, 5]), ([0, 0], [7, 9])]:
            base = {"k": (10, [prev])}
            self.assertEqual(extend(base, rec)["k"][1][-1], want)
        for i, v in enumerate([5, 12, [[0, 5], [0, 6], [9, 7]]]):
            row = rec["images"]["k"].copy()
            row[i] = v
            with self.assertRaises(ValueError):
                extend(base, {**rec, "images": {"k": row}})
