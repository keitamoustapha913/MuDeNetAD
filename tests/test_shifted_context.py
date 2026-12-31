import unittest
from unittest.mock import Mock

import numpy as np

from shifted_context import ShiftedReview, error, limits
from shifted_context_audit import votes


class ShiftedTests(unittest.TestCase):
    def test_patch_can_move_within_training_examples(self):
        image = np.zeros((40, 40, 3), np.uint8)
        image[18:23, 18:23] = 200
        bank = np.stack([np.roll(image, i, axis=0) for i in [3, -4, 6]])
        self.assertLess(error(bank, image, (20, 20), 2), 0.2)
        bank[-1] = 0
        self.assertAlmostEqual(error(bank, image, (20, 20), 2), 200, places=3)

    def test_healthy_limits_and_strict_vote(self):
        first, extra = limits([[1.0, 2.0, 3.0], [1.0, 4.0, 1.0], [2.0, 4.0, 4.0]])
        np.testing.assert_array_equal(first, [2, 4, 4])
        np.testing.assert_array_equal(extra, [3, 4, 5])
        self.assertFalse(votes([3, 5, 4], first)["all"])
        self.assertTrue(votes([3, 5, 4], first)["majority"])
        with self.assertRaises(ValueError):
            limits([[1, 2, 3]])

    def test_review_only_accepts_three_unusual_scales(self):
        model = ShiftedReview.__new__(ShiftedReview)
        model.cutoff = np.array([2, 4, 6])
        image = np.zeros((40, 40, 3), np.uint8)
        base = np.zeros((40, 40), bool)
        mask = ~base
        model.candidate = Mock(return_value=(mask, [3, 5, 6]))
        self.assertIs(model.review(image, base), base)
        model.candidate.return_value = (mask, [3, 5, 7])
        self.assertIs(model.review(image, base), mask)
        self.assertIs(model.review(image, mask), mask)
        self.assertEqual(model.candidate.call_count, 2)

    def test_pair_selects_review_using_original_mask(self):
        from outline_pair import OutlinePair, combine

        model = OutlinePair.__new__(OutlinePair)
        model.extent = Mock()
        model.shifted = Mock()
        empty = np.zeros((4, 4), bool)
        model.review(None, empty)
        model.shifted.review.assert_called_once()
        model.extent.review.assert_not_called()
        model.review(None, ~empty)
        model.extent.review.assert_called_once()
        rows = {"a": [2, 0, 0], "b": [4, 1, 1]}
        with self.assertRaises(ValueError):
            combine(rows, {"a": [2, 2, 2]}, {})
        self.assertEqual(combine(rows, {}, {"a": [2, 2, 2]})["a"], [2, 2, 2])
