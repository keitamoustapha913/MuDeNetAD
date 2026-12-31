import unittest

import numpy as np

from dense_growth import grow


class GrowthTest(unittest.TestCase):
    def test_only_connected_weak_evidence_is_included(self):
        field = np.array([[8, 6, 0, 6], [0, 0, 0, 6], [3, 4, 0, 5]], "f")
        actual = grow(field, 7, 3)
        expected = np.zeros_like(field, bool)
        expected[0, :2] = True
        np.testing.assert_array_equal(actual, expected)

    def test_growth_preserves_alerts_at_all_thresholds(self):
        rng = np.random.default_rng(42)
        for field in rng.normal(size=(24, 32, 32)).astype("f"):
            strict = field > 3.5
            np.testing.assert_array_equal(grow(field, 3.5, 3.5), strict)
            for floor in (1.0, 2.0, 3.0):
                out = grow(field, 3.5, floor)
                self.assertEqual(out.any(), strict.any())
                self.assertFalse((strict & ~out).any())
                self.assertFalse((out & (field <= floor)).any())

    def test_threshold_equality_does_not_trigger(self):
        field = np.full((3, 3), 5.0, "f")
        self.assertFalse(grow(field, 5, 0).any())
        with self.assertRaises(ValueError):
            grow(field, 5, 6)
