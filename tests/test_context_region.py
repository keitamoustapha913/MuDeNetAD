import unittest

import numpy as np

from context_region import RegionRule, regions


class RegionTests(unittest.TestCase):
    def test_mass_counts_excess_separately(self):
        field = np.array([[3.0, 0.0, 4.0], [3.0, 0.0, 0.0]])
        labels, values = regions(field, 1.0)
        np.testing.assert_array_equal(values[labels], [[4, 0, 3], [4, 0, 0]])

    def test_strict_limit_and_area(self):
        held = np.zeros((20, 16, 16))
        held[0, 0, 0] = 5
        rule = RegionRule(held, False)
        self.assertFalse(rule.predict(held[0]).any())
        field = np.zeros((16, 16))
        field[5:7, 5:7] = 2
        self.assertEqual(rule.predict(field).sum(), 4)

    def test_frequent_activity_is_discounted(self):
        held = np.zeros((20, 16, 16))
        held[:, 0, 0] = 4
        rule = RegionRule(held, True)
        self.assertGreater(rule.level[0, 0], rule.level[2, 2])
