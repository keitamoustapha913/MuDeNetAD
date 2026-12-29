import unittest

import numpy as np
import torch

from normal_parts import site_surface_mark as marks


class SurfaceMarkTests(unittest.TestCase):
    def setUp(self):
        self.images = np.full((8, 80, 96, 3), 235, "B")
        self.mark = self.images[0].copy()
        self.mark[14:28, 24:26] = 20
        self.ref = marks.fit(self.images)

    def test_held_out_mark_raises_limit(self):
        self.images[1] = self.mark
        ref, limit = marks.calibrate(self.images, self.images[:1])
        self.assertGreater(limit, 1)
        self.assertLess((marks.channels(self.mark)[2] / ref).max(), 1)

    def test_samples_repeat_without_changing_normals(self):
        a = marks.samples(self.images, self.ref, 42, 8)
        np.testing.assert_array_equal(a, marks.samples(self.images, self.ref, 42, 8))
        self.assertEqual(a.shape, (8, 5, 48, 48))
        self.assertTrue(a[:, 4].any())
        self.assertTrue((self.images == 235).all())

    def test_ignore_unconnected_neural_prediction(self):
        self.mark[40:45, 46:48] = 100
        net = torch.nn.Conv2d(4, 1, 1)
        with torch.no_grad():
            net.weight.zero_()
            net.weight[0, 1] = 1
            net.bias.fill_(-0.2)
        direct, expanded, learned = marks.outlines(self.mark, self.ref, net)
        self.assertGreater(expanded.sum(), direct.sum())
        self.assertEqual(learned.sum(), 28)
        self.assertFalse(learned[41, 46])
        self.assertTrue(learned[15, 25])
