import unittest

import numpy as np

from normal_parts.band_outline import Outline, choose, edges, limits_from, outline
from normal_parts.band_outline_results import replay


class BandOutlineTests(unittest.TestCase):
    def setUp(self):
        self.cal = [[1.0, 0.4, 50, 12], [1.1, 0.6, 40, 9]]
        self.limits = limits_from(self.cal)

    def test_find_displaced_edges(self):
        view = np.zeros((80, 100, 3), float)
        view[8:67, 13:88] = 100
        self.assertEqual(edges(view, 10), [3, -2, -2, -3])

    def test_fill_occluded_region_only_inside_largest_contour(self):
        spread = np.zeros((100, 100))
        spread[10:75, 10:65] = 50
        spread[30:55, 30:55] = 0
        spread[80:85, 85:90] = 30
        result = outline(spread, 0.2)
        self.assertTrue(result[40, 40])
        self.assertFalse(result[82, 87])
        self.assertFalse(outline(np.zeros_like(spread), 0.2).any())

    def test_protect_familiar_empty_or_local_predictions(self):
        self.assertEqual(choose([1, 1, 45, 30], self.limits, 70, 100), "mid")
        for stats in [
            [1, 0.4, 45, 30],
            [1, 1, 15, 30],
            [1, 1, 45, 24],
            [0.6, 1, 45, 30],
        ]:
            self.assertIsNone(choose(stats, self.limits, 70, 100))
        self.assertIsNone(choose([1, 1, 45, 30], self.limits, 50, 100))
        with self.assertRaises(ValueError):
            limits_from([])

    def test_unavailable_profile(self):
        self.assertIsNone(Outline.fit(None, []))

    def test_replay_does_not_consult_overlap_for_selection(self):
        rows = {"a": {"x": [10, 7, 70]}}
        data = {
            "a": {
                "cal": self.cal,
                "images": {"x": [10, [1, 1, 45, 30], {"mid": [0, 60]}]},
            }
        }
        profiles = {"a": {"area": 100}}
        self.assertEqual(replay(rows, data, profiles)["a"]["x"], [10, 0, 60])
        self.assertEqual(rows["a"]["x"], [10, 7, 70])
        with self.assertRaises(ValueError):
            replay(rows, data, {})
        data["a"]["images"]["x"][0] = 20
        with self.assertRaises(ValueError):
            replay(rows, data, profiles)
