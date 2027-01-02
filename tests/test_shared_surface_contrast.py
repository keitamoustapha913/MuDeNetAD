import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_surface_contrast import Context, Review, opposing, segment


class SurfaceContrastTests(unittest.TestCase):
    def setUp(self):
        self.crop = np.zeros((80, 80, 3), "B")
        self.crop[:] = (30, 50, 180)
        self.crop[28:52, 28:52] = (30, 150, 90)
        self.weights = np.zeros((80, 80), "f")
        self.weights[24:56, 24:56] = 1

    def test_opposing_changes_reject_shared_brightness(self):
        self.assertGreater(opposing(self.crop).max(), 0)
        self.crop[:, :, 1] = self.crop[:, :, 2]
        self.assertEqual(opposing(self.crop).max(), 0)

    def test_minority_color_follows_evidence(self):
        self.crop[16:22, 16:22] = (30, 150, 90)
        mask = segment(self.crop, self.weights)
        self.assertTrue(mask[40, 40])
        self.assertFalse(mask[19, 19])
        self.assertFalse(mask[0, 0])

    def test_uniform_color_or_no_evidence(self):
        self.assertFalse(segment(self.crop, self.weights * 0).any())
        self.assertFalse(segment(self.crop * 0, self.weights).any())

    def test_require_both_signals_and_keep_previous_warnings(self):
        model = Mock()
        model.response.return_value = self.weights
        review = Review([], {0: model}, {0: np.array([0.5, 0.1])})
        prior = np.zeros(self.crop.shape[:2], bool)
        prior[1, 2] = True
        with patch(
            "normal_parts.shared_surface_contrast.groups",
            return_value=[(0, [(0, 0, 80, self.crop)])],
        ):
            out = review.options(self.crop, prior)
            self.assertTrue(out["joint"][40, 40] and out["joint"][1, 2])
            self.assertEqual(prior.sum(), 1)
            model.response.return_value = self.weights * 0.5
            out = review.options(self.crop, prior)
            np.testing.assert_array_equal(out["joint"], prior)
            self.assertTrue(out["opposing"][40, 40])

    def test_context_calibration_preserves_rng(self):
        state = torch.get_rng_state()
        net = Context.learn([self.crop], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        field = net.response(self.crop)
        self.assertEqual(field.shape, (80, 80))
        self.assertTrue(np.isfinite(field).all())
