import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.mark_revisit_check import edits, score
from normal_parts.material_marks import Marks


class RevisitTests(unittest.TestCase):
    def setUp(self):
        self.area = np.ones((100, 100), bool)
        self.model = Marks(
            self.area, 2, 0, None, None, (), (None, ()), 24, (None, 1.0), True
        )
        self.hits = [
            ((x, 50, 0.0), np.zeros((33, 21, 3), "B")) for x in (20, 40, 60, 80)
        ]
        self.mask = np.zeros_like(self.area)
        self.mask[50, 10] = True

    def test_no_alarm_no_revisit(self):
        with patch("normal_parts.material_marks.ratings") as ratings:
            self.assertIsNone(self.model.revisit_candidates(self.hits, None))
            ratings.assert_not_called()

    def test_both_networks_must_support_added_pixels(self):
        fields = np.zeros((2, 33, 21))
        fields[0, 14:19, 10] = 2.0
        fields[1, 16, 10] = 1.0
        self.area[50, 18] = False
        with (
            patch(
                "normal_parts.material_marks.ratings",
                return_value=np.array([2.0, -1.0, 0.0, 1.0]),
            ),
            patch("normal_parts.mark_outline.logits", return_value=fields) as infer,
        ):
            result = self.model.revisit_candidates(self.hits, self.mask)
            self.assertEqual(len(infer.call_args.args[1]), 2)
            self.assertIs(infer.call_args.args[1][1], self.hits[-1][1])
        self.assertTrue(result[50, 10])
        self.assertTrue(result[50, 19:23].all())
        self.assertEqual(result.sum(), 5)
        self.assertEqual(self.mask.sum(), 1)

    def test_individual_coverage_counts_touching_shapes_separately(self):
        strokes = np.zeros((2, 10, 10), "B")
        strokes[0, 4, :5] = 1
        strokes[1, 4, 5:] = 1
        mask = strokes[0].astype(bool)
        self.assertEqual(score(mask, strokes)[:3], [1, 0, 0])
        mask[4, 5] = True
        self.assertEqual(score(mask, strokes)[:3], [1, 1, 0])
        mask[4, 6:8] = True
        self.assertEqual(score(mask, strokes)[:3], [1, 1, 1])

    def test_repeatable_edits(self):
        image = np.full((100, 100, 3), 200, "B")
        a, b = [next(edits([image], self.area, 6231, 3)) for _ in range(2)]
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(a[1].shape, (3, 100, 100))
        self.assertTrue(np.all(a[1].any((1, 2))))
