import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_bare_ends import BareEnds, consensus, endpoints, outline, scores


class BareEndsTest(unittest.TestCase):
    def setUp(self):
        self.pair = np.array([[30.0, 40.0], [70.0, 40.0]])
        self.pairs = np.stack([self.pair, self.pair + 2, self.pair + 25])
        self.shape = (80, 100)

    def test_isolated_high_score_does_not_win(self):
        score, pair = consensus(self.pairs, np.array([5.0, 3.0, 15.0]), 10)
        self.assertEqual(score, 3.0)
        np.testing.assert_array_equal(pair, self.pair + 1)
        for subset in (self.pairs[:0], self.pairs[:1], self.pairs[1:]):
            self.assertIsNone(consensus(subset, np.ones(len(subset)), 10)[1])

    def test_symmetric_end_hypotheses_leave_span_intact(self):
        mask = outline(self.shape, self.pair, 10.0, 14.0)
        self.assertTrue(mask[40, 20] and mask[40, 80])
        self.assertFalse(mask[40, 50] or mask[10, 50])
        np.testing.assert_array_equal(
            mask, outline(self.shape, self.pair[::-1], 10.0, 14.0)
        )

    def test_sample_both_directions(self):
        image = np.zeros((*self.shape, 3), np.uint8)
        image[40, 30] = 255
        data = endpoints(image, self.pairs, 10.0)
        self.assertEqual(data.shape, (3, 2, 37, 49))
        self.assertEqual(data[0, 0, 18, 24], 255)
        net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(19 * 25, 1))
        np.testing.assert_allclose(scores(net, data), scores(net, data[:, ::-1].copy()))

    @patch.object(BareEnds, "match")
    def test_local_warning_preserved_and_calibration_strict(self, match):
        model = SimpleNamespace(
            compact=SimpleNamespace(
                pattern=np.zeros((12, 12)), population=SimpleNamespace(count=2)
            ),
            span=SimpleNamespace(dense=(None, None, None, 10)),
        )
        review = BareEnds(None, 3.0, 14.0)
        mask = np.zeros(self.shape, bool)
        self.assertIs(review.predict(model, None, mask), mask)
        match.assert_not_called()
        mask[:] = True
        match.return_value = (3.0, self.pair)
        self.assertIs(review.predict(model, None, mask), mask)
        match.return_value = (4.0, self.pair)
        self.assertFalse(review.predict(model, None, mask)[40, 50])
