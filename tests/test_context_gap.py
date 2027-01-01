import unittest

import numpy as np
import torch

from context_gap import batch, discover
from context_gap_report import prior, summary
from context_gap_vote import strongest, votes


class GapTests(unittest.TestCase):
    def test_separation(self):
        stack = np.zeros((8, 70, 80), "uint8")
        self.assertIsNone(discover(stack))
        stack[:, 10:-10, 10:-10] = 45
        self.assertEqual(discover(stack), 0)
        stack[:, 0, :] = 45
        stack[:, -1, :] = 45
        stack[:, :, 0] = 45
        stack[:, :, -1] = 45
        self.assertIsNone(discover(stack))

    def test_erasure(self):
        x, y = batch(np.ones((4, 72, 80), bool), np.random.default_rng(42))
        self.assertTrue(y.any())
        self.assertFalse(y[::4].any())
        self.assertTrue((x + y == 1).all())

    def test_view_inversion(self):
        mask = np.zeros((39, 62), bool)
        mask[12:22, 32:43] = True
        a = votes(torch.nn.Identity(), mask)
        self.assertEqual(a.shape, (8, 39, 62))
        self.assertTrue((a == mask).all())

    def test_largest_mass(self):
        field = np.array([[2, 2, 0, 3]], "f")
        v, m = strongest(field, np.ones_like(field, bool))
        self.assertEqual(v, 4)
        np.testing.assert_array_equal(m, [[1, 1, 0, 0]])

    def test_baseline(self):
        for seed in (42, 7):
            self.assertEqual(summary(prior(seed))[1:3], [29, 0])

    def test_fill_only(self):
        from context_gap_vote import VoteReview

        detector = VoteReview.__new__(VoteReview)
        mask = np.eye(9, dtype=bool)
        detector.options = lambda image: [("mean", mask)]
        prior = np.fliplr(mask)
        self.assertIs(detector.refine(None, prior, 4), prior)
        result = detector.refine(None, np.zeros_like(prior), 2)
        self.assertTrue(result[mask].all())
        self.assertGreater(result.sum(), mask.sum())

    def test_border_replay(self):
        from context_gap_report import border

        for seed in (42, 7):
            base = summary(prior(seed))
            scores = dict(border(seed))
            self.assertGreater(scores[4][1], base[1])
            self.assertEqual(scores[4][0], base[0])
            self.assertEqual(scores[4][2:5], base[2:5])
            self.assertGreater(scores[4][5], base[5])
            self.assertGreater(scores[4][6], scores[0][6])
            self.assertGreater(scores[4][6], scores[8][6])
