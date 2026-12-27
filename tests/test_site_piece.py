import unittest

import numpy as np

from normal_parts.site_piece import align, density, library
from normal_parts.site_piece_results import apply


class PieceTest(unittest.TestCase):
    def test_fill_ratio(self):
        full = np.ones((20, 30), bool)
        self.assertAlmostEqual(density(full), 1)
        full[2:18, 2:28] = False
        self.assertLess(density(full), 0.4)
        self.assertEqual(density(np.zeros_like(full)), 0)

    def test_partial_near_image_boundary(self):
        mask = np.zeros((61, 61), bool)
        mask[27:34, 21:40] = True
        gray = mask.astype("f") * 200
        gray[30, 40:53] = 100
        bank = library(mask, gray)
        im = np.zeros((60, 65, 3), np.uint8)
        seen = np.zeros(im.shape[:2], bool)
        seen[3:10, :12] = True
        im[seen] = 200
        masks = align(im, seen, np.array([6, 6]), bank)
        for m in masks:
            self.assertEqual(m.shape, seen.shape)
            self.assertFalse(m[-10:].any())
            self.assertFalse(m[:, -10:].any())
        self.assertFalse((masks[0] & seen).any())

    def test_partial_control(self):
        old = {"p": {"a": [90, 0, 0], "b": [40, 2, 20]}, "q": {"z": [10, 5, 10]}}
        rec = {
            "p": {"a": ["partial"] + [[85, 88]] * 5, "b": ["joined"] + [[36, 37]] * 5},
            "q": None,
        }
        self.assertEqual(apply(old, rec, extra=False)["p"]["b"], old["p"]["b"])
        self.assertEqual(apply(old, rec)["p"]["b"], [40, 36, 37])
        self.assertEqual(apply(old, rec)["p"]["a"], [90, 85, 88])
        self.assertEqual(apply(old, rec)["q"], old["q"])
        with self.assertRaises(ValueError):
            apply(old, {})
