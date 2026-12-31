import unittest

import numpy as np

from landmark_reach import bounds, paint


class ReachTest(unittest.TestCase):
    def test_perfect_precision_still_limited_by_unreachable_pixels(self):
        result = bounds([(100, 0), (50, 50), (50, 10)])
        self.assertEqual(result["overlap"], 2)
        self.assertEqual(result["count"], 3)
        self.assertAlmostEqual(result["ceiling"], 200 * 60 / 260)

    def test_decoder_is_contained_in_projected_footprint(self):
        rng = np.random.default_rng(42)
        xy = np.array([[0, 0], [20.6, 15.2], [15, 11]])
        support = rng.integers(0, 2, (3, 24, 24)).astype("f")
        for r in (3, 15, 34):
            region = paint((29, 37), xy, r, support)
            decoded = paint((29, 37), xy, r, support * rng.random(support.shape))
            self.assertFalse((decoded & ~region).any())
            self.assertTrue(decoded.any())

    def test_empty_selection_and_duplicates(self):
        region = np.ones((24, 24), "f")
        self.assertFalse(paint((25, 25), [], 5, []).any())
        self.assertEqual(paint((25, 25), [[10, 10]] * 2, 5, [region] * 2).sum(), 121)
