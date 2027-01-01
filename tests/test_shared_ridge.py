import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_ridge import Inspector, Ridge, color_model, outline, support


class RidgeTest(unittest.TestCase):
    def setUp(self):
        self.fg = np.zeros((42, 42), bool)
        self.fg[20, :16] = True
        self.image = np.zeros((42, 42, 3), "B")
        self.image[self.fg, 0] = 100
        self.prior = np.zeros_like(self.fg)

    def test_learn_color_without_assuming_a_channel(self):
        for channel in range(3):
            bank = np.zeros((2, 42, 42, 3), "B")
            self.assertIsNone(color_model(bank))
            bank[:, 19:22, :, channel] = 200
            w, b = color_model(bank)
            self.assertAlmostEqual(bank[0, 20, 5] @ w - b, 1)
            self.assertAlmostEqual(bank[0, 10, 5] @ w - b, 0)

    def test_support_follows_a_slanted_line(self):
        tilted = self.fg.copy()
        tilted[20 + np.rint(np.arange(29) / 7).astype(int), 1:30] = True
        a, b = support(np.stack([self.fg, tilted]))
        self.assertAlmostEqual(a, 15 / 29)
        self.assertEqual(b, 1)

    def test_short_tip_ignores_isolated_neighbor(self):
        self.fg[20, 28:33] = True
        mask, bent = outline(self.fg)
        self.assertFalse(bent)
        self.assertTrue(mask[20, 16])
        self.assertFalse(mask[20, 5])

    def test_bend_includes_both_positions(self):
        self.fg[20 + np.arange(12), 15 + np.arange(12)] = True
        mask, bent = outline(self.fg)
        self.assertTrue(bent)
        self.assertTrue(mask[29, 24])
        self.assertTrue(mask[20, 24])

    def test_both_ends_and_inventory_guard(self):
        model = SimpleNamespace(
            parts=SimpleNamespace(typical=600), decoder=lambda _: torch.zeros(1, 444)
        )
        ridge = Ridge(model, np.array([0.01, 0, 0]), 0, 0.8)
        row = (np.eye(2, 3) * 2, self.image[::2, ::2], np.eye(2, 3), self.image)
        other = (*row[:3], np.zeros_like(self.image))
        for pair in [[row, other], [other, row]]:
            with patch("normal_parts.shared_ridge.views", return_value=[pair]):
                z = ridge.options(self.image, self.prior)["complete"]
                self.assertTrue(z[20, 20])
                self.assertFalse(z[20, 4])
                old = self.prior.copy()
                old[0:4] = True
                self.assertIs(ridge.options(self.image, old)["complete"], old)

    def test_disabled(self):
        self.assertIsNone(Ridge.learn(None, [self.image], [self.image]))
        base = SimpleNamespace(predict=lambda image: self.prior)
        self.assertIs(Inspector(base, None).predict(self.image), self.prior)
