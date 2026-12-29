import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import site_color_review as review


class ColorReviewTest(unittest.TestCase):
    def setUp(self):
        self.span = SimpleNamespace(dense=(20, [np.ones((2, 2)), np.eye(2)]))
        self.photo = np.zeros((30, 30, 3), "B")

    def test_area_uses_full_view_sampling_grid(self):
        self.assertEqual(review.area_budget(self.span), 12)
        self.span.dense = (10, self.span.dense[-1])
        self.assertEqual(review.area_budget(self.span), 3)

    def test_two_scales_must_agree_at_same_location(self):
        field = np.zeros((30, 30, 2), "f")
        with patch.object(review.colors, "fields", return_value=field):
            field[:10, :10, 0] = 4
            field[20:, 20:, 1] = 6
            self.assertNotIn("coincident", review.review(self.photo, [], [1, 2], {}))
            field[:10, :10, 1] = 4
            self.assertNotIn("coincident", review.review(self.photo, [], [1, 2], {}))
            field[:10, :10, 1] = 5
            self.assertIn("coincident", review.review(self.photo, [], [1, 2], {}))

    def test_keeps_empty_large_unqualified_and_empty_network_outputs(self):
        rows = [(True, False, area, 0, 0) for area in (0, 12, 13)]
        previous = {s: {"completed": rows} for s in (7, 42)}
        root = Mock()
        root.glob.return_value = ["a", "b", "c"]
        masks = {
            "coincident": np.eye(30, dtype=bool),
            "expanded": np.zeros((30, 30), bool),
        }
        with (
            patch("normal_parts.data.read", return_value=self.photo) as read,
            patch.object(review, "review", return_value=masks),
        ):
            result = review.extend(
                root, previous, {42: (None, self.span)}, ([], [], {42: {}})
            )
        read.assert_called_once_with("b")
        self.assertEqual(result[7]["coincident"], rows)
        self.assertEqual(result[42]["expanded"], rows)
        self.assertEqual(result[42]["completed"], rows)
        self.assertEqual([r[2] for r in result[42]["coincident"]], [0, 30, 13])
