from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from normal_parts.free_end import FreeEnd, views
from normal_parts.free_end_results import replay


class EndTests(TestCase):
    def test_reverse_swaps_views_and_preserves_choice(self):
        image = np.zeros((100, 180, 3), np.uint8)
        image[42:59, 60:120] = 180
        image[40:60, 40:60] = 255
        ends = np.asarray([[60, 50], [120, 50]], dtype=float)
        a = views(image, ends, 20)
        b = views(image, ends[::-1], 20)
        np.testing.assert_array_equal(a, b[::-1])
        model = FreeEnd(None, 20, None)
        model.scores = Mock(
            side_effect=[
                {"choice": np.array([1.0, 0.0])},
                {"choice": np.array([0.0, 1.0])},
            ]
        )
        first = model.masks(image, ends)["choice_1.0"]
        second = model.masks(image, ends[::-1])["choice_1.0"]
        np.testing.assert_array_equal(first, second)
        self.assertTrue(first[50, 40])
        self.assertFalse(first[50, 140])

    def test_only_matched_proposals_change(self):
        rows = {"one": [10, 2, 8], "two": [10, 3, 8]}
        candidate = [10, {"both": [2, 8], "single": [1, 4]}]
        data = dict.fromkeys(rows, candidate)
        new = replay(rows, data, "single")
        self.assertEqual(new, {"one": [10, 1, 4], "two": [10, 3, 8]})
        self.assertEqual(rows["one"], [10, 2, 8])
