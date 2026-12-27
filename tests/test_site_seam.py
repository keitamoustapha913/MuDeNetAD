import unittest

import numpy as np

from normal_parts.site_seam import candidates, supported
from normal_parts.site_seam_results import apply


class SeamTest(unittest.TestCase):
    def test_limit(self):
        self.assertTrue(supported(100, 50, False, 150))
        self.assertFalse(supported(100, 50, True, 151))
        self.assertTrue(supported(100, 101, True, 250))
        self.assertFalse(supported(100, 101, False, 250))
        self.assertFalse(supported(0, 101, True, 250))

    def test_transpose_symmetry(self):
        core = np.zeros((24, 32), bool)
        core[8:16, 9:18] = True
        region = np.ones_like(core)
        region[:6] = False
        a = np.zeros(core.shape)
        a[5:13, 2:10] = 2
        b = np.zeros_like(a)
        masks = dict(candidates(core, region, a, b))
        other = dict(candidates(core.T, region.T, b.T, a.T))
        self.assertFalse(any((m & ~region).any() for m in masks.values()))
        np.testing.assert_array_equal(masks["mean"], other["mean"].T)

    def test_validation(self):
        rows = {"x": [90, 40, 50]}
        local = {"x": [90, {"local": [60, 70]}]}
        repair = {"x": [90, True, {"linear3": [72, 120]}]}
        counts = {"x": {"original": [72, 120], "mean": [80, 95]}}
        self.assertEqual(apply(rows, local, repair, counts)["x"], [90, 72, 120])
        self.assertEqual(rows["x"], [90, 40, 50])
        with self.assertRaises(ValueError):
            apply(rows, local, repair, {})
        counts["x"]["original"] = [71, 120]
        with self.assertRaises(ValueError):
            apply(rows, local, repair, counts)
