from unittest import TestCase

import numpy as np
import torch

from normal_parts.patch_density import Flow, PatchDensity, features
from normal_parts.shadow_transfer import transfer


class DensityTests(TestCase):
    def test_identity_before_training(self):
        x = torch.randn(11, 14)
        net = Flow()
        torch.testing.assert_close(net(x), 0.5 * x.square().sum(-1))

    def test_finite_on_flat_background(self):
        x = np.full((64, 64, 3), 87, np.uint8)
        f = features(x)
        self.assertEqual(f.shape, (16, 16, 14))
        self.assertTrue(np.isfinite(f).all())
        model = PatchDensity.learn([x] * 8, [x] * 2, 42, steps=2)
        self.assertEqual(model.masks(x), {})

    def test_shadow_keeps_texture_and_reproducibility(self):
        tile = np.zeros((112, 112, 4), np.uint8)
        tile[20:90, 20:90, :] = 255
        tile[20:90:4, 20:90, :3] = 130
        crop = np.full((64, 64, 3), 150, np.uint8)
        first = transfer(crop, [tile], np.random.default_rng(42))
        second = transfer(crop, [tile], np.random.default_rng(42))
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a, b)
        im, mask = first
        self.assertGreater(mask.sum(), 0)
        self.assertLess(im[mask > 0.9].mean(), 100)
        self.assertGreater(im[mask > 0.9].std(), 1)
        self.assertTrue((crop == 150).all())

    def test_constant_background_and_no_motion(self):
        from normal_parts.dim_repetition import moving
        from normal_parts.spatial_density import reference

        x = np.ones((10, 120, 128), np.float32)
        mean, scale = reference(x)
        self.assertTrue((scale > 0).all())
        np.testing.assert_array_equal(mean, x[0])
        self.assertIsNone(moving(np.zeros((10, 120, 128, 3), np.uint8)))

    def test_motion_follows_normal_variation(self):
        from normal_parts.dim_repetition import moving

        images = np.zeros((10, 220, 230, 3), np.uint8)
        images[::2, 25:150, 60:195] = 150
        box, area, light = moving(images)
        self.assertTrue(area[50, 90])
        self.assertFalse(area[15, 20])
        self.assertGreater(box[0], box[1])
        self.assertGreater(light, 0)
