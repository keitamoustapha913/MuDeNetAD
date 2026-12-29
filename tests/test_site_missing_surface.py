import unittest

import numpy as np
import torch

from normal_parts import site_missing_surface as surface


class MissingSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.train = np.full((10, 64, 80, 3), 210, "B")
        self.train[:, :, :10] = 15
        self.model = surface.fit(self.train)
        self.limits = surface.calibrate(self.train, self.model)
        self.ref = self.train[0, :, :, 0].astype("f")

    def test_normal_edge_motion_is_tolerated(self):
        im = self.train[0].copy()
        im[:, :12] = 15
        self.assertIsNone(surface.propose(im, self.model, self.limits))

    def test_only_component_at_peak_is_retained(self):
        im = self.train[0].copy()
        im[8:24, 20:36] = 15
        im[36:52, 48:64] = 15
        point = surface.propose(im, self.model, self.limits)
        self.assertIsNotNone(point)
        mask = surface.outline(im, self.ref, point)
        self.assertEqual(mask.sum(), 256)
        self.assertTrue(mask[point])
        self.assertFalse(surface.outline(im, self.ref, (0, 0)).any())

    def test_synthetic_labels_and_network_output(self):
        data = surface.synthetic(self.train, self.ref, 42, count=4)
        self.assertEqual(data.shape, (4, 5, 48, 48))
        self.assertTrue(data[:, 4].any())
        np.testing.assert_array_equal(
            data, surface.synthetic(self.train, self.ref, 42, count=4)
        )
        net = torch.nn.Conv2d(4, 1, 1)
        with torch.no_grad():
            net.weight.zero_()
            net.weight[0, 2] = 1
            net.bias.fill_(-0.2)
        im = self.train[0].copy()
        im[10:20, 30:40] = 10
        self.assertEqual(surface.outline(im, self.ref, (15, 35), net).sum(), 100)
