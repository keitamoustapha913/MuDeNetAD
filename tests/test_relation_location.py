import unittest

import numpy as np

from relation_location import adjust, reference


class LocationTest(unittest.TestCase):
    def test_repeated_peak_suppressed_only_near_normal_location(self):
        normal = np.zeros((32, 32), "f")
        normal[0, 0] = 10
        query = normal.copy()
        query[0, 9] = query[0, 10] = 10
        adjusted = adjust(query, reference([normal, normal]))
        for name in ("standard", "residual"):
            self.assertEqual(adjusted[name][0, 0], 0)
            self.assertEqual(adjusted[name][0, 9], 0)
            self.assertEqual(adjusted[name][0, 10], 10)
        np.testing.assert_array_equal(adjusted["both"], query)

    def test_negative_scores_and_variation(self):
        a = np.full((24, 24), -3, "f")
        b = a + 2
        scores = adjust(b, reference([a, b]))
        np.testing.assert_array_equal(scores["standard"], 0.5)
        np.testing.assert_array_equal(scores["residual"], 0)
        with self.assertRaises(ValueError):
            reference([a])
