import unittest

import numpy as np
import torch

from normal_parts.site_texture_loss import (
    TextureLoss,
    response,
    segment,
    train_boundary,
)
from normal_parts.site_texture_loss_check import simulate


class TextureLossTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(
            256, size=(128, 160, 3), dtype="B"
        )
        self.region = np.ones((32, 40), bool)

    def test_geometric_mean_handles_zero_gradient_and_edges(self):
        features = np.ones((32, 40, 15), "f")
        features[10:20, 10:20, 3] = 0
        self.region[:8] = False
        f = response(features, self.region)
        self.assertTrue(np.isfinite(f).all())
        self.assertGreater(f[15, 15], f[1, 1])

    def test_simulation_respects_truth_and_image_edges(self):
        changed, truth = simulate(self.image, self.region, np.random.default_rng(11))
        self.assertTrue(truth.any())
        np.testing.assert_array_equal(changed[~truth], self.image[~truth])
        self.assertIsNone(simulate(self.image, ~self.region, np.random.default_rng(11)))

    def test_skip_missing_calibration_and_preserve_existing_warning(self):
        self.assertIsNone(TextureLoss.learn([], [], [], 42))
        model = TextureLoss([self.region], np.array([np.inf]), None)
        self.assertIs(model.predict(None, self.region), self.region)
        self.assertFalse(
            model.predict(self.image, np.zeros(self.image.shape[:2], bool)).any()
        )

    def test_center_component_and_crop_clipping(self):
        class Positive(torch.nn.Module):
            def forward(self, x):
                return torch.ones_like(x[:, :1])

        mask = segment(Positive(), self.image, (0, 0))
        self.assertEqual(mask.sum(), 50 * 50)
        self.assertFalse(mask[-1, -1])

    def test_training_preserves_random_state(self):
        before = torch.random.get_rng_state()
        net = train_boundary([self.image], [self.region], 7, steps=1)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertFalse(net.training)
