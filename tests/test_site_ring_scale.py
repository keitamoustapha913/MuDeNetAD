import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_ring_scale as rs


class RingScaleTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((180, 180, 3), "B")
        cv.circle(self.im, (90, 90), 46, (145,) * 3, -1)
        cv.circle(self.im, (90, 90), 23, (0,) * 3, -1)
        self.peaks = np.array([[8.0, 90.0, 90.0]])
        self.views = rs.radialmap(self.im, self.peaks, 20)
        self.model = rs.RingScale(SimpleNamespace(radius=10), None, 0.7, 1.0)
        self.prior = np.zeros((180, 180), bool)
        self.prior[5, 5] = True

    def test_refine_offset_and_resample_at_other_scales(self):
        peak = rs.hcenters(self.im, self.peaks + [0, 4, -3], 10)
        np.testing.assert_allclose(peak[0, 1:], [90, 90], atol=1)
        self.assertEqual(rs.radialmap(self.im, peak, 14).shape, (1, 80, 128))

    @patch.object(rs, "holepred", return_value=np.array([2.0]))
    def test_strong_rim_excludes_open_center(self, _):
        added, chosen = self.model.review(self.prior, self.peaks, self.views)
        self.assertTrue(added[5, 5])
        self.assertFalse(chosen[5, 5])
        self.assertFalse(chosen[90, 90])
        self.assertTrue(chosen[90, 125])
        self.assertFalse(chosen[90, 150])
        self.assertIs(
            self.model.review(self.prior, self.peaks, self.views * 0)[1], self.prior
        )

    @patch.object(rs, "holepred", return_value=np.array([1.0]))
    def test_requires_excess_over_normal_scores(self, _):
        self.assertIs(
            self.model.review(self.prior, self.peaks, self.views)[1], self.prior
        )
        self.assertIsNone(rs.RingScale.learn(None, [self.im], [self.im], 42))

    def test_synthetic_training_preserves_rng_and_scores_each_center(self):
        bank = np.repeat(self.views[None], 2, axis=1)
        bank[:, 1] = 0
        state = torch.random.get_rng_state()
        net = rs.holefit(bank, 1, 7)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        scores = rs.holepred(net, bank)
        self.assertEqual(scores.shape, (1, 2))
        self.assertTrue(np.isfinite(scores).all())
