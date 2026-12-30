import unittest

import numpy as np

from normal_parts.mobile_clear import clearance, project
from normal_parts.mobile_clear_results import extend


class SingleEdge(unittest.TestCase):
    def setUp(self):
        self.z = np.zeros((51, 200), "B")
        self.row = (np.array([50, 80]), np.array([1.0, 0.0]), 80, self.z, 60)
        self.ratio = np.array([2.0, 2.0, 12.0])

    def test_check_both_sides_and_reject_truncated_views(self):
        self.assertEqual(clearance(self.row, self.ratio), 0)
        for x in [36, 150]:
            self.z[:, x : x + 10] = 200
            self.assertEqual(clearance(self.row, self.ratio), 200)
            self.assertEqual(clearance(self.row, self.ratio, both=False), 0)
            self.z[:] = 0
        self.assertTrue(np.isinf(clearance((*self.row[:-1], 4), self.ratio)))

    def test_avoid_projecting_outside_enclosure(self):
        roi = np.ones((160, 180), bool)
        roi[:, 145:] = False
        scores = np.array([-2.0, -1.0])
        first, typical, scaled = project(self.row, scores, 32, self.ratio, roi)
        self.assertTrue(first[80, 150])
        self.assertTrue(scaled[80, 20])
        self.assertFalse(typical[80, 20])
        self.assertIsNone(project(self.row, scores, 32, self.ratio, roi & False))

    def test_review_only_small_predictions(self):
        base = {"a": (100, [[0, 0]]), "b": (100, [[10, 30]]), "c": (100, [[80, 150]])}
        images = {k: [2.0, 100, [[0, 70], [25, 32], [50, 70]]] for k in base}
        record = {"images": images, "limit": 1.0, "paired": {"images": {}, "limit": 0}}
        rows = extend(base, record)
        self.assertEqual(
            [row[1][-1] for row in rows.values()], [[50, 70], [50, 70], [80, 150]]
        )
        images["a"][0] = 1.0
        with self.assertRaises(ValueError):
            extend(base, record)
