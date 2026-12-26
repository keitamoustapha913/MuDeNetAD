from unittest import TestCase

import numpy as np
import torch

from normal_parts.contrast_insert import ContrastNet, features


class ContrastTests(TestCase):
    def test_constant_surface_has_neutral_detail(self):
        image = np.full((32, 48, 3), 27, dtype=np.uint8)
        out = features(image)
        np.testing.assert_array_equal(out[:, :, :3], image)
        np.testing.assert_array_equal(out[:, :, 3:], 128)

    def test_faint_repeating_edges_survive_brightness_changes(self):
        image = np.full((32, 48, 3), 27, dtype=np.uint8)
        image[:, ::3] += 5
        detail = features(image)[:, :, 3:]
        self.assertGreater(np.ptp(detail), 40)
        np.testing.assert_array_equal(detail, features(image + 80)[:, :, 3:])

    def test_training_and_inference_use_same_channels(self):
        x = np.random.default_rng(42).integers(256, size=(2, 64, 64, 3), dtype=np.uint8)
        model = ContrastNet().eval()
        out = model(torch.from_numpy(x))
        self.assertEqual(out.shape, (2, 32, 32))
        np.testing.assert_allclose(out[0].detach().numpy(), model.raw(x[0]), atol=1e-6)
        out.sum().backward()
        self.assertTrue(torch.isfinite(model.first[0][0].weight.grad).all())
