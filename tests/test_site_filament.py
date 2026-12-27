import unittest

import numpy as np

from normal_parts import site_filament as f
from normal_parts.site_filament_results import apply


class TestFilament(unittest.TestCase):
    def test_no_candidates(self):
        train = np.zeros((8, 64, 64, 3), "B")
        inspect = f.learn(train, train, (42, 7))
        for mask in inspect(train[0]).values():
            self.assertFalse(mask.any())

    def test_frequency(self):
        a = np.float32([[4, 8, 36, 8]])
        ref = f.reference_lines([a, a + 18], (48, 64))
        self.assertAlmostEqual(float(f.persistence(ref, a)[0]), 0.5)
        self.assertEqual(ref[40, 0], 0)

    def test_aligned_extension(self):
        a = np.float32(
            [[5, 10, 30, 10], [34, 14, 59, 14], [26, 30, 49, 30], [10, 10, 10, 35]]
        )
        mask = f.outline(a, 0, (48, 72))
        self.assertTrue(mask[12, 54])
        self.assertFalse(mask[30, 40])
        self.assertFalse(mask[29, 10])

    def test_preserve_alerts(self):
        old = np.eye(10, dtype=bool)
        prop = np.ones_like(old)
        result = f.supplement(
            lambda im: {42: prop, 7: prop}, None, {42: old, 7: ~prop}, "spatial"
        )
        self.assertIs(result[42], old)
        self.assertIs(result[7], prop)
        self.assertEqual(apply({"a": [10, 2, 4]}, {"a": [10, 0, 9]}), {"a": [10, 2, 4]})

    def test_reject_other_photos(self):
        with self.assertRaises(ValueError):
            apply({}, {"a": [0, 0, 3]})

    def test_skip_inventory(self):
        old = {42: np.zeros((4, 4), bool)}
        for route in ["stationary", "mobile"]:
            self.assertIs(f.supplement(None, None, old, route), old)
