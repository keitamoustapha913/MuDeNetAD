import unittest

import numpy as np

from normal_parts.shared_site_limits import limits, outline


class SiteLimitsTest(unittest.TestCase):
    def test_relative_range_transfers_between_positions(self):
        low, high = limits(np.array([[8, 20], [10, 20], [10, 26]]))
        np.testing.assert_allclose(low, [8, 16])
        np.testing.assert_allclose(high, [13, 26])

    def test_empty_site_cannot_calibrate(self):
        with self.assertRaises(ValueError):
            limits(np.array([[1, 0], [1, 0]]))

    def test_vacancy_and_surplus_have_different_outlines(self):
        ids = np.repeat([[0, 0, 1, 1, 1, 1, 1]], 5, axis=0)
        material = np.zeros_like(ids, bool)
        material[2, 4] = True
        mask = outline(material, ids, np.array([True, False]), np.array([False, True]))
        self.assertTrue(mask[:, :2].all())
        self.assertEqual(mask[:, 2:].sum(), 9)
