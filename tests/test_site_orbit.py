import unittest

import numpy as np

from normal_parts.site_orbit import accept, peaks, vacancy
from normal_parts.site_orbit_results import apply


class OrbitTest(unittest.TestCase):
    def test_isolated_centers(self):
        y, x = np.ogrid[:50, :100]
        sat = (
            np.uint8(
                ((y - 25) ** 2 + (x - 20) ** 2 < 100)
                | ((y - 25) ** 2 + (x - 75) ** 2 < 100)
            )
            * 200
        )
        points = peaks(sat, np.ones_like(sat, bool), 90, 10)
        self.assertEqual(set(points), {(25, 20), (25, 75)})

    def test_unmatched_position(self):
        mask = np.ones((80, 80), bool)
        layouts = np.tile([[10, 10], [40, 40], [70, 70]], (24, 1, 1))
        gap = vacancy(mask, [(70, 69), (11, 12)], layouts, 8)
        self.assertTrue(gap[40, 40])
        self.assertFalse(gap[70, 70])
        np.testing.assert_array_equal(vacancy(mask, [], layouts, 8), mask)

    def test_agreement(self):
        self.assertFalse(accept(["uniform"] * 2, [1, 1], 90, 100))
        self.assertTrue(accept(["uniform"] * 2, [0.95, 1], 0, 100))
        self.assertFalse(accept(["uniform", "ok"], [1, 1], 0, 100))
        self.assertFalse(accept(["type"] * 2, [1, 1], 0, 100))
        self.assertFalse(accept(["missing"] * 2, [0.85, 1], 0, 100))
        self.assertFalse(accept(["extra"] * 2, [1, 1], 150, 100))

    def test_replay(self):
        old = {"p": {"k": [100, 0, 0]}}
        rec = {"area": 100, "rate": 1, "rows": {"k": ["uniform", 80, 100]}}
        data = {"p": {"42": rec, "7": rec}}
        self.assertEqual(apply(old, data, "7")["p"]["k"], [100, 80, 100])
        self.assertEqual(apply(old, data, "42", "count"), old)
        with self.assertRaises(ValueError):
            apply(old, {}, "42")
