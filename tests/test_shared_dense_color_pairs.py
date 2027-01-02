import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import shared_dense_color_pairs as pairs


class PairTests(unittest.TestCase):
    def setUp(self):
        self.old = np.zeros((96, 160), bool)
        self.old[10:46, 10:46] = True
        self.old[10:46, 100:136] = True
        self.old[85, 30] = True
        self.center = np.array([0, 0])

    def test_spread_is_largest_within_photo_distance(self):
        points = np.array([[0, 0], [1, 1], [3, 4]])
        self.assertEqual(pairs.spread(points), 5)
        self.assertEqual(pairs.spread(points[::-1] + 31), 5)

    def test_color_differences_ignore_common_brightness(self):
        im = np.full((64, 64, 3), (10, 20, 40), "B")
        xy = np.array([[30, 30]])
        expected = np.array([[-30, -5]])
        np.testing.assert_array_equal(pairs.colors(im, xy), expected)
        np.testing.assert_array_equal(pairs.colors(im + 10, xy), expected)

    def test_threshold_and_tie_leave_warnings_intact(self):
        with (
            patch.object(pairs, "colors", return_value=np.array([[0, 0], [3, 4]])),
            patch.object(pairs, "read", return_value=None),
        ):
            self.assertIs(pairs.compare(None, self.old, self.center, 5), self.old)
            self.assertIs(
                pairs.compare(None, self.old, np.array([1.5, 2]), 1), self.old
            )

    def test_remove_only_more_typical_part(self):
        with (
            patch.object(pairs, "read", return_value=None),
            patch.object(pairs, "colors", return_value=np.array([[10, 10], [1, 1]])),
        ):
            result = pairs.compare(None, self.old, self.center, 5)
        expected = self.old.copy()
        expected[:, 100:] = False
        np.testing.assert_array_equal(result, expected)
        self.assertTrue(self.old[20, 110])

    def test_skip_blank_single_and_multiple_large_regions(self):
        three = self.old.copy()
        three[60:90, 80:110] = True
        with patch.object(pairs, "read", side_effect=AssertionError):
            for mask in [np.zeros_like(self.old), self.old[:, :80], three]:
                self.assertIs(pairs.compare(None, mask, self.center, 1), mask)
