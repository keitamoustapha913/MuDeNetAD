import unittest

import numpy as np

from normal_parts.zone_boundary import ZoneBoundary, bounds, constrain


class BoundaryTests(unittest.TestCase):
    def test_learn_separators_in_both_directions(self):
        image = np.zeros((80, 80))
        image[:, 8:12] = 100
        image[:, 57:62] = 120
        image[9:11] = 180
        image[60:63] = 200
        self.assertEqual(
            bounds(image, (10, 10, 50)), [(8, 11), (57, 61), (9, 10), (60, 62)]
        )
        self.assertEqual(bounds(np.zeros_like(image), (10, 10, 50)), [None] * 4)

    def test_large_crossing_keeps_uncertain_edge(self):
        mask = np.ones((5, 20), bool)
        result = constrain(mask, [(6, 8), None, None, None])
        self.assertFalse(result[:, :6].any())
        self.assertTrue(result[:, 6:].all())
        self.assertTrue(mask.all())

    def test_small_crossing_stops_at_near_edge(self):
        mask = np.ones((5, 20), bool)
        result = constrain(mask, [None, (16, 18), None, None])
        self.assertTrue(result[:, :17].all())
        self.assertFalse(result[:, 17:].any())

    def test_no_contact_or_total_removal_abstains(self):
        mask = np.ones((5, 20), bool)
        for edge in [(0, 1), (24, 26), None]:
            self.assertIs(constrain(mask, [edge, None, None, None]), mask)
        self.assertIsNone(ZoneBoundary.learn(None, []))
