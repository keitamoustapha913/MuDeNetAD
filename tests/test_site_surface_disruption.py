import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_surface_disruption as surface


class SurfaceDisruptionTest(unittest.TestCase):
    def setUp(self):
        self.train = np.zeros((4, 64, 80, 3), "B")
        self.train[:, 16:48, 20:60] = np.arange(4)[:, None, None, None] * 20 + 150
        self.val = self.train[:2].copy()

    def test_reference_and_calibration_are_separate(self):
        self.train[0, :, 5:8] = 255
        grad, limit = surface.calibrate(self.train, self.val)
        self.assertEqual(grad[:, 5].max(), 0)
        self.assertGreater(limit, 1)
        self.assertGreaterEqual(limit, surface.peak(self.train[0], grad))
        self.assertGreater(grad[:, 20].max(), 0)

    def test_training_is_repeatable_and_keeps_source_intact(self):
        images = np.random.default_rng(42).integers(0, 255, self.train.shape, dtype="B")
        original = images.copy()
        avg, std = surface.statistics(images)
        state = torch.random.get_rng_state()
        first = surface.learn(images, avg, std, 42, steps=2)
        second = surface.learn(images, avg, std, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        np.testing.assert_array_equal(images, original)
        for a, b in zip(first.parameters(), second.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_outline_keeps_only_supported_components(self):
        field = np.zeros((32, 32), "f")
        field[5:10, 5:10] = 0.9
        field[20:23, 20:23] = 0.9
        score = np.zeros_like(field)
        score[6, 4] = 2
        mask = surface.outline(field, score, 1)
        np.testing.assert_array_equal(mask[:15], field[:15] > 0.5)
        self.assertEqual(mask.sum(), 25)
        self.assertFalse(surface.outline(field, score, 2).any())

    def test_network_cannot_exceed_edge_bound(self):
        image = self.train[0].copy()
        image[25:35, 30:40] = 0
        avg, std = surface.statistics(self.train)
        grad = surface.gradient_fit(self.train)
        net = torch.nn.Conv2d(9, 1, 1)
        _, score = surface.local(image, avg, std, net, grad)
        self.assertLessEqual(score.max(), surface.peak(image, grad) + 1e-6)

    @patch.object(surface, "learn", side_effect=AssertionError("unnecessary fit"))
    def test_healthy_and_occupied_images_need_no_training(self, _learn):
        test = self.val.copy()
        test[1, :, 5:8] = 255
        self.assertEqual(
            surface.review(
                [self.train, self.val, test], np.array([[False, False], [True, True]])
            ),
            {},
        )
