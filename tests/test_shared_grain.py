import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import torch

from normal_parts import shared_grain as grain


class GrainTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((128, 160))
        self.ms = [
            (x > 10) & (x < 65) & (y > 20) & (y < 100),
            (x > 95) & (x < 150) & (y > 20) & (y < 100),
        ]
        self.z = np.zeros((128, 160, 3), np.float32)
        self.avg = np.array([[0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
        self.active = np.array([True, False])

    def test_texture_survives_equal_average(self):
        y, x = np.indices((512, 640))
        a = np.repeat((((x + y) % 2) * 200).astype("B")[:, :, None], 3, axis=2)
        b = np.full_like(a, 100)
        self.assertTrue(
            np.array_equal(
                cv.resize(a, (160, 128), interpolation=cv.INTER_AREA),
                cv.resize(b, (160, 128), interpolation=cv.INTER_AREA),
            )
        )
        self.assertGreater(
            grain.features(a)[:, 6].mean(), grain.features(b)[:, 6].mean() + 50
        )

    def test_frequency_deficit(self):
        centers = torch.tensor([[0.0], [1.0]])
        x = torch.tensor([[[0.0]] * 20 + [[1.0]] * 20])
        counts = grain.histogram(x, centers)[0]
        mask = np.ones((4, 10), bool)
        self.assertEqual(grain.shortfall(x, mask, [(centers, counts)]), 0)
        self.assertAlmostEqual(
            grain.shortfall(x * 0, mask, [(centers, counts)]), 0.8, places=5
        )
        self.assertEqual(grain.shortfall(x * 0, mask, [(centers, counts * 0)]), 0)

    def test_constant_vocabulary(self):
        c = grain.vocabulary(torch.ones(2, 20, 3), 8, 0)
        self.assertTrue(torch.isfinite(c).all())

    def test_mixed_regions(self):
        f = np.array([[0.02, 0.58, 0.40], [0.02, 0.36, 0.62]])
        coarse = grain.regpredict(self.ms, self.active, self.z, f, self.avg, False)
        mix = grain.regpredict(self.ms, self.active, self.z, f, self.avg)
        self.assertFalse(coarse[50, 120])
        self.assertTrue(mix[50, 120] and mix[50, 30])
        self.assertFalse(mix[50, 80])

    def test_partial_move(self):
        self.z[35:60, 20:50, 2] = 1
        f = np.array([[0.05, 0.55, 0.4], [0.01, 0.01, 0.98]])
        mask = grain.regpredict(self.ms, self.active, self.z, f, self.avg)
        self.assertTrue(mask[45, 30])
        self.assertFalse(mask[80, 30] or mask[45, 120])

    def test_partial_empty(self):
        self.z[35:60, 20:50, 0] = 1
        f = np.array([[0.3, 0.7, 0], [0.01, 0.01, 0.98]])
        mask = grain.regpredict(self.ms, self.active, self.z, f, self.avg)
        self.assertTrue(mask[45, 30])
        self.assertFalse(mask[80, 30])

    def test_fallback(self):
        base, net = Mock(), Mock()
        empty = np.zeros((8, 8), bool)
        self.assertIs(
            grain.Inspector(base, None).predict(None), base.predict.return_value
        )
        net.predict.return_value = empty
        self.assertIs(
            grain.Inspector(base, net).predict(None), base.base.predict.return_value
        )
        net.predict.return_value = ~empty
        self.assertIs(
            grain.Inspector(base, net).predict(None), net.predict.return_value
        )
