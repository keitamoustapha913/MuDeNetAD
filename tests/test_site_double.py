import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_double import WidthReview, envelope, profile
from normal_parts.site_double_results import replay


class TestWidthReview(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((10, 12), bool)
        self.mask[1:3] = True
        self.mask[5:7, 3:8] = True
        self.limit = np.full(12, 2)

    def test_alignment_and_repeated_bins(self):
        m = np.arange(6)[:, None] < [3, 1, 1, 2, 1, 4]
        self.assertEqual(profile([m, np.ones((2, 3), bool)], 3).tolist(), [3, 2, 4])

    def test_no_fill_if_observed_in_training(self):
        self.assertFalse(envelope(self.mask, profile([self.mask], 12), 3).any())

    def test_width_must_persist(self):
        self.assertFalse(envelope(self.mask, self.limit, 5.1).any())
        self.limit[5] = 0
        self.assertFalse(envelope(self.mask, self.limit, 3).any())

    def test_fill_only_between_outer_edges(self):
        expected = np.zeros_like(self.mask)
        expected[1:7, 3:8] = True
        np.testing.assert_array_equal(envelope(self.mask, self.limit, 5), expected)

    @patch("normal_parts.site_double.path")
    def test_neural_confirmation_and_orientation(self, path):
        path.return_value = 2, self.mask
        model = Mock()
        model.bridge.width = 4
        model.bridge.orient.side_effect = lambda x: x.swapaxes(0, 1)
        review = WidthReview(model, self.limit)
        im = np.zeros((16, 10, 3))
        prior = np.zeros((16, 10), bool)
        self.assertIs(review.refine(im, prior), prior)
        path.assert_not_called()
        prior[0, 0] = True
        model.options.return_value = {"learned": prior}
        self.assertIs(review.refine(im, prior), prior)
        prior[5, 3] = True
        new = review.refine(im, prior)
        self.assertEqual(new.shape, prior.shape)
        self.assertEqual(new.sum(), 30)
        self.assertTrue(new[5:10, 1:7].all())

    def test_replay_checks_confirmation(self):
        rows = {"a": [10, 2, 3]}
        record = [[2], {"width": {}, "confirmed": {"a": [10, 7, 8]}}]
        with self.assertRaises(ValueError):
            replay(rows, record, "confirmed")
        record[1]["width"]["a"] = [10, 7, 8]
        self.assertEqual(replay(rows, record, "confirmed")["a"], [10, 7, 8])
