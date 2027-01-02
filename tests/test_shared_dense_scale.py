import unittest

import numpy as np
import torch
from torch import nn

from normal_parts.shared_dense_covariance import Reference
from normal_parts.shared_dense_scale import channels, extract, frame, maps, moments
from normal_parts.shared_surface_shading import inputs


class DenseScaleTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(
            256, size=(31, 62, 3), dtype=np.uint8
        )
        self.net = nn.Sequential(
            nn.Conv2d(9, 16, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=3, dilation=3),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )

    def test_control_and_proportional_sizes(self):
        self.assertEqual(frame(self.image, None).shape, (128, 160, 3))
        self.assertEqual(frame(self.image, 160).shape, (80, 160, 3))
        self.assertEqual(frame(self.image.transpose(1, 0, 2), 320).shape, (320, 160, 3))

    def test_training_channels_and_score(self):
        x = inputs([self.image])
        torch.testing.assert_close(channels(self.image), x[0], rtol=0, atol=5e-6)
        features = extract(self.net, self.image)
        self.assertEqual(features.shape, (33, 16, 31))
        torch.testing.assert_close(torch.from_numpy(features[0]), self.net(x)[0, 0])

    def test_constant_reference_and_local_change(self):
        ref = moments(self.net, [self.image] * 2, 62)
        x = ref[0].copy()
        x[1, 5, 5] += 1
        fields = maps(x, ref)
        self.assertTrue(all(np.isfinite(v).all() for v in fields.values()))
        self.assertGreater(fields["early"][5, 5], 0)
        self.assertEqual(fields["early"][0, 0], 0)
        self.assertFalse(fields["late"].any())

    def test_joint_distance_detects_broken_correlation(self):
        samples = np.ones((4, 9, 3, 3), "f")
        samples[:2, :, :, :2] = -1
        ref = Reference.learn(samples)
        good = ref.maps(samples[-1])
        changed = samples[-1].copy()
        changed[:, :, 0] = -1
        bad = ref.maps(changed)
        np.testing.assert_allclose(good[0], bad[0])
        self.assertTrue(np.isfinite(bad[1]).all())
        self.assertTrue((bad[1] > good[1]).all())
