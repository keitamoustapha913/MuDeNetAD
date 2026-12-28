import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_curved import Curved, fields, fit, outline, simulate
from normal_parts.site_exposure import Support


class CurvedTest(unittest.TestCase):
    def setUp(self):
        self.crop = np.full((96, 96, 3), 160, "uint8")
        self.empty = np.zeros((96, 96), bool)
        self.support = Support(~self.empty, 32, 100)

    def test_artificial_label_covers_every_edit(self):
        image = self.crop[::2, ::2].copy()
        rng = np.random.default_rng(16)
        changed = False
        for _ in range(10):
            altered, label = simulate(image, rng)
            self.assertTrue(np.all(altered[label == 0] == image[label == 0]))
            self.assertTrue(0 <= label.min() <= label.max() <= 1)
            changed |= bool((label > 0).any())
        self.assertTrue(changed)

    def test_fit_preserves_rng_and_resolution(self):
        before = torch.get_rng_state()
        net = fit([self.crop] * 4, 16, steps=2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        control, smooth, raw = next(fields(net, [self.crop]))
        self.assertEqual(raw.shape, (48, 48))
        self.assertEqual(smooth.shape, raw.shape)
        self.assertFalse(control.any())

    def test_disconnected_border_peak_is_ignored(self):
        a = np.zeros((48, 48), "f")
        a[0, 0] = 1
        a[20:24, 23:27] = 0.8
        self.assertEqual(outline(a).sum(), 16)

    def test_compare_outlines_at_same_limit(self):
        model = Curved(self.support, None, np.array([1.0, 0.5]))
        raw = np.zeros((48, 48), "f")
        raw[20:28, 20:28] = 1
        smooth = raw.copy()
        smooth[18:30, 18:30] = 0.8
        with (
            patch(
                "normal_parts.site_curved.crops", return_value=[((48, 48), self.crop)]
            ),
            patch("normal_parts.site_curved.fields", return_value=[(raw, smooth, raw)]),
        ):
            control, a, b = model.options(self.crop, self.empty)
        self.assertFalse(control.any())
        self.assertGreater(b.sum(), a.sum())
        self.assertTrue(a[48, 48])
        self.assertFalse(b[2, 2])
        for mask in model.options(self.crop, b):
            self.assertIs(mask, b)

    def test_no_surface(self):
        self.assertIsNone(Curved.learn(None, [], [], 42))
