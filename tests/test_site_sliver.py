import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_sliver import Sliver, synth, window


class SliverTest(unittest.TestCase):
    def setUp(self):
        outer = np.zeros((240, 120), bool)
        outer[80:220, 30:90] = True
        self.obj = SimpleNamespace(
            outer=outer, core=outer, centers=np.zeros((1, 3)), template=None
        )
        self.im = np.full((*outer.shape, 3), 120, "B")
        self.empty = np.zeros_like(outer)
        self.mu = np.full((1, 120, 60, 3), 120, "f")
        self.model = Sliver(
            self.obj, window(self.obj), self.mu, np.zeros_like(self.mu), None, 6.0
        )

    def test_rotate_into_same_crop(self):
        expected = self.obj.outer[20:140, 30:90]
        for j in range(4):
            region = np.rot90(self.obj.outer, j)
            turn, box, width = window(SimpleNamespace(outer=region))
            self.assertEqual(width, 60)
            np.testing.assert_array_equal(np.rot90(region, turn)[box], expected)

    def test_too_little_free_space(self):
        self.assertIsNone(window(SimpleNamespace(outer=self.obj.outer[65:])))
        self.assertIsNone(Sliver.learn(None, [], [], 42))

    def test_synthetic_mask_repeats(self):
        def generate():
            return synth(
                self.mu[0],
                self.mu[0],
                np.ones_like(self.mu[0]),
                np.random.default_rng(42),
            )

        features, mask = generate()
        self.assertEqual(features.shape, (40, 20, 7))
        self.assertTrue(mask.any())
        np.testing.assert_array_equal(generate()[1], mask)

    @patch("normal_parts.site_sliver.pose", return_value=(0, 0))
    def test_preserve_dark_change(self, _):
        self.im[50:100, 48:60] = 0
        self.assertIs(self.model.options(self.im, self.empty)[-1], self.empty)

    @patch("normal_parts.site_sliver.pose", return_value=(0, 0))
    def test_filter_disconnected_predictions(self, _):
        class Predictor:
            def __call__(self, x):
                out = torch.full((1, 1, 40, 20), -10.0)
                out[:, :, 10:27, 6:10] = 10
                out[:, :, :4, -3:] = 10
                return out

        self.model.net = Predictor()
        self.im[50:100, 48:60] = 220
        result = self.model.options(self.im, self.empty)[-1]
        self.assertTrue(result[75, 54])
        self.assertFalse(result[25, 86])
        prior = self.empty.copy()
        prior[210, 60] = True
        self.assertIs(self.model.options(self.im, prior)[-1], prior)
