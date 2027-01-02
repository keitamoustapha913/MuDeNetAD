import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_pose_anchor import Review, correlate, offset, shift, train


class AnchorTests(unittest.TestCase):
    def test_signed_circular_offsets_even_and_odd(self):
        for size in [(9, 13), (10, 12)]:
            reference = torch.zeros((1, 3, *size))
            reference[0, 1, 1, 2] = 1
            query = torch.roll(reference, (-3, 4), (-2, -1))
            np.testing.assert_array_equal(
                offset(correlate(query, reference)), [[-3, 4]]
            )

    def test_learning_is_repeatable_and_preserves_rng(self):
        x = torch.ones((8, 3, 12, 16))
        state = torch.get_rng_state()
        a = train(x, [(3, 2, 4, 5)], 7, steps=2)
        b = train(x, [(3, 2, 4, 5)], 7, steps=2)
        self.assertTrue(torch.equal(a.template, b.template))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_translation_rejects_lost_pixels(self):
        prior = np.eye(10, dtype=bool)
        self.assertIs(shift(prior, (1, 0)), prior)
        empty = np.zeros_like(prior)
        empty[3, 4] = True
        self.assertTrue(shift(empty, (2, -1))[5, 3])

    def test_unrelated_warning_is_preserved(self):
        placement = Mock()
        prior = np.eye(32, dtype=bool)
        placement.options.return_value = {"placed": ~prior}
        review = Review(placement, None, None, None)
        self.assertTrue(all(v is prior for v in review.options(None, prior).values()))

    @patch("normal_parts.shared_pose_anchor.positions")
    def test_limits_and_agreement(self, predict):
        prior = np.zeros((80, 80), bool)
        prior[32, 32] = True
        placement = Mock()
        placement.options.return_value = {"placed": prior}
        review = Review(placement, None, None, np.array([2, 2]))
        image = np.zeros((80, 80, 3), "B")
        predict.return_value = np.array([[[2, 0], [3, 0]]])
        out = review.options(image, prior)
        self.assertIs(out["mean"], prior)
        self.assertTrue(out["network"][44, 32])
        self.assertIs(out["agree"], prior)
        predict.return_value = np.array([[[4, 0], [3, 0]]])
        self.assertTrue(review.options(image, prior)["agree"][44, 32])


class LiveReviewTests(unittest.TestCase):
    def test_inactive_preserves_base_and_active_selects_network(self):
        from normal_parts.shared_pose_anchor import Inspector

        base, review = Mock(), Mock()
        prior = np.eye(4, dtype=bool)
        base.predict.return_value = prior
        image = np.zeros((4, 4, 3), "B")
        self.assertIs(Inspector(base, None).predict(image), prior)
        review.options.return_value = {"network": ~prior, "mean": prior}
        np.testing.assert_array_equal(Inspector(base, review).predict(image), ~prior)
        review.options.assert_called_once_with(image, prior)
