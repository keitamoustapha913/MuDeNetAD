import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_tinted as t


class SeedNet(torch.nn.Module):
    def forward(self, x):
        return (x[:, 3:4] - 0.5) * 20


class TintedTest(unittest.TestCase):
    def setUp(self):
        self.m = np.zeros((64, 64), bool)
        self.m[7:49, 14:52] = True
        self.im = np.zeros((64, 64, 3), "B")
        self.im[self.m] = [120, 180, 210]

    def test_region_limits_extraction(self):
        self.assertFalse(t.pieces([self.im], ~self.m))
        parts = t.pieces([self.im], self.m)
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0][1].sum(), self.m.sum())

    def test_partial_warnings_inside_synthetic_target(self):
        parts = t.pieces([self.im], self.m)
        x = t.make([self.im], parts, 7, 12)
        self.assertTrue(torch.equal(x, t.make([self.im], parts, 7, 12)))
        self.assertTrue((x[:, 3] <= x[:, 4]).all())
        self.assertTrue((x[:, 3] < x[:, 4]).any())

    def test_rotated_views_realign_at_border(self):
        self.m[:] = False
        self.m[:14, 4:16] = True
        p = t.probability(SeedNet(), self.im, self.m)
        np.testing.assert_array_equal(p > 0.5, self.m)

    def test_no_color_or_no_inventory(self):
        self.assertIsNone(t.Tinted.learn(None, [], [], 42))
        model = t.Tinted(None, 20, 110, 900)
        for m in [self.m, self.m & False]:
            self.assertTrue(all(a is m for a in model.options(self.im * 0, m)))

    def test_partial_expansion_only_for_small_bright_warnings(self):
        prob = np.full(self.m.shape, 0.2)
        prob[0, 0] = 0.8
        with patch.object(t, "probability", return_value=prob):
            model = t.Tinted(None, 20, 110, 2000)
            wide, bright, partial = model.options(self.im, self.m)
            self.assertEqual(wide.sum(), self.m.sum() + 1)
            self.assertTrue(partial.all())
            self.assertTrue(np.array_equal(bright, wide))
            model.minimum = 500
            self.assertTrue(np.array_equal(model.options(self.im, self.m)[-1], wide))
            self.assertIs(model.options(self.im // 2, self.m)[-1], self.m)
