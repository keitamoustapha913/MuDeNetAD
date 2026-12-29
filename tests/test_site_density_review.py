import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts import site_density_review as review


class DensityReviewTests(unittest.TestCase):
    def test_strict_margins_and_third_peak_boundary(self):
        raw = np.array([[6, 2], [4, 1]], "f")
        self.assertEqual(set(review.options(raw, 3, (4, 4))), {"lower_margin"})
        masks = review.options(raw, 2, (4, 4))
        self.assertEqual(set(masks), set(review.METHODS[1:]))
        self.assertEqual(masks["density_review"].sum(), 8)
        self.assertFalse(review.options(raw, 0, (4, 4)))

    def test_review_does_not_consult_truth_to_decide(self):
        rows = [
            (True, False, 0, 0, 0),
            (False, True, 0, 4, 0),
            (False, False, 0, 4, 0),
            (False, False, 2, 4, 1),
        ]
        strong = np.full((2, 2), 9, "f")
        weak = np.ones((2, 2), "f")
        truth = Mock(return_value=np.ones((2, 2), bool))
        results = review.review(
            rows, range(4), [strong, strong, weak, strong], 3, (2, 2), truth
        )
        truth.assert_called_once_with(1)
        self.assertEqual(
            results["density_review"],
            [(True, False, 4, 0, 0), (False, True, 4, 4, 4), *rows[2:]],
        )
        self.assertEqual(results["item_density"], rows)
        self.assertEqual(rows[1][2], 0)

    def test_misaligned_stream_raises(self):
        with self.assertRaises(ValueError):
            review.review([], [], [np.zeros((2, 2))], 2, (2, 2), None)
