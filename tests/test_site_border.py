import unittest

import numpy as np

from normal_parts.site_border import grow
from normal_parts.site_border_results import apply


class BorderTests(unittest.TestCase):
    def test_follow_faint_extension_until_gap(self):
        im = np.zeros((80, 80, 3), np.uint8)
        mask = np.zeros(im.shape[:2], bool)
        mask[20:60, 30:42] = True
        im[mask, 2] = 200
        im[20:60, 42:47, 2] = 50
        im[20:60, 49:51, 2] = 70
        im[25, 29, 2] = 255
        for turn in range(4):
            out = np.rot90(grow(np.rot90(im, turn), np.rot90(mask, turn), 100), -turn)
            self.assertTrue(out[mask].all())
            self.assertTrue(out[21:59, 42:47].all())
            self.assertFalse(out[:, 49:].any())
            self.assertFalse(out[:, 29].any())

    def test_no_proposal(self):
        rows = {"a": {"x": [10, 2, 20]}, "b": {"z": [0, 0, 0]}}
        self.assertEqual(apply(rows, {"a": {"x": None}, "b": None}), rows)
        with self.assertRaises(ValueError):
            apply(rows, {"a": {}, "b": None})
