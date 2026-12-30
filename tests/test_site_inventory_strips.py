import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_inventory_strips as strips


class StripTests(unittest.TestCase):
    def test_limit_uses_only_midpoints_in_learned_region(self):
        region = np.zeros((10, 20), bool)
        region[4, 6] = True
        lines = np.array([[8, 8, 16, 8], [0, 2, 12, 2]], "f")
        scores = np.array([3, 8], "f")
        np.testing.assert_array_equal(strips.maxima(scores, lines, region), [8, 3])
        np.testing.assert_array_equal(strips.maxima(scores, lines, ~region), [8, 8])

    def test_second_highest_counts_match_literal_leave_one_out(self):
        counts = np.array([[500, 70, 20], [22, 70, 600], [1, 70, 5], [0, 70, 13]])
        expected = max(
            strips.excess(row, np.delete(counts, i, axis=0).max(0)).sum()
            for i, row in enumerate(counts)
        )
        with (
            patch.object(strips, "bins", side_effect=lambda im: im),
            patch.object(strips, "histogram", side_effect=lambda x: x),
        ):
            top, limit = strips.color_reference(counts, [])
            self.assertEqual(limit, expected)
            np.testing.assert_array_equal(top, counts.max(0))
            _, limit = strips.color_reference(counts, [[4000, 0, 0]])
            self.assertEqual(limit, 2950)

    def test_keep_only_connected_color_change(self):
        image = np.zeros((50, 80, 3), "B")
        image[10:20, 10:40, 1] = 100
        image[30:40, 10:40, 1] = 100
        seed = np.zeros(image.shape[:2], bool)
        seed[12:16, 12:16] = True
        mask = strips.extend(image, seed)
        self.assertTrue(mask[14, 34])
        self.assertFalse(mask[34, 34])
        np.testing.assert_array_equal(strips.extend(image * 0, seed), seed)

    def test_empty_edges_and_no_excess_do_not_create_masks(self):
        image = np.full((64, 80, 3), 80, "B")
        histogram = strips.histogram(strips.bins(image))
        detector = strips.Strips(None, None, None, None, (histogram, 0))
        self.assertEqual(detector.predict(image), (None,) * 4)
