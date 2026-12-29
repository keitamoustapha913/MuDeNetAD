import unittest

import numpy as np
import torch

from normal_parts.site_dark_fraction import DarkFraction, brightness, lower_tail


class DarkFractionTests(unittest.TestCase):
    def test_tail_uses_only_selected_material(self):
        field = np.arange(300).reshape(15, 20)
        region = field >= 100
        self.assertEqual(lower_tail(field, region), 100.5)
        self.assertEqual(lower_tail(field, field == 3), 3)

    def test_direct_control_respects_healthy_minimum_and_previous_mask(self):
        image = np.full((120, 120, 3), 100, np.uint8)
        parts = [(np.ones((15, 15), bool), 0)]
        model = DarkFraction.learn(parts, [image], [image - 10], 7, "direct")
        blank = np.zeros(image.shape[:2], bool)
        self.assertEqual(model.parts[0][1], 90)
        self.assertFalse(model.predict(image - 10, blank).any())
        prior = np.eye(120, dtype=bool)
        self.assertIs(model.predict(image, prior), prior)

    def test_network_outputs_stay_in_triggered_region(self):
        image = np.full((120, 120, 3), 100, np.uint8)
        left = np.zeros_like(brightness(image), bool)
        left[:, :15] = True
        net = torch.nn.Conv2d(6, 1, 1)
        with torch.no_grad():
            net.weight.zero_()
            net.bias.fill_(1)
        model = DarkFraction([(left, 90), (~left, 90)], net)
        image[20:50, 10:40] = 0
        out = model.predict(image, np.zeros(image.shape[:2], bool))
        self.assertTrue(out[:, :60].all())
        self.assertFalse(out[:, 60:].any())

    def test_degenerate_dark_limit_abstains(self):
        image = np.zeros((100, 100, 3), np.uint8)
        parts = [(np.ones((10, 10), bool), 0)]
        self.assertIsNone(DarkFraction.learn(parts, [image], [], 42, "learned"))
