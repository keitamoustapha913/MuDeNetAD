import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_pitch as pitch


class PitchTest(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:43, :80]
        self.grid = np.stack([x + 10, y + 5], -1).astype(float)
        self.coords = self.grid[7:36] - [10, 5]
        self.shape = (60, 110)
        self.p = np.zeros((43, 80, 3), "B")

    def test_learn_spacing_and_reject_flat(self):
        self.assertIsNone(pitch.spacing([self.p]))
        for lag in (4, 6, 9):
            self.p[:, :, 1] = 125 + 80 * np.cos(2 * np.pi * np.arange(80) / lag)
            self.assertEqual(pitch.spacing([self.p]), lag)

    def test_period_channel_and_control(self):
        a = torch.arange(40).float().remainder(5).expand(1, 3, 29, 40)
        period = pitch.inputs(a, 5)
        self.assertEqual(period.shape, (1, 5, 29, 40))
        self.assertTrue(
            torch.allclose(
                period[:, 4, :, 8:-8], torch.zeros_like(period[:, 4, :, 8:-8])
            )
        )
        self.assertGreater(float(pitch.inputs(a, 4)[:, 4].max()), 0)
        self.assertFalse(pitch.inputs(a, None)[:, 4].any())

    def test_linear_center_and_blank(self):
        self.assertIsNone(pitch.recenter(self.p))
        self.p[17:24] = 190
        crop, coords = pitch.recenter(self.p)
        self.assertEqual(crop.shape, (29, 80, 3))
        np.testing.assert_allclose(coords[14, :, 1], 20, atol=0.1)
        self.assertTrue(pitch.supported(coords))
        self.assertFalse(pitch.supported(coords + [0, 15]))

    def test_peak_component_only_and_boundary_growth(self):
        f = np.zeros((21, 66), "f")
        f[1:4, 10:22] = 0.95
        f[11:14, 39:45] = 0.7
        core, margin = pitch.localize(self.shape, self.grid, self.coords, f, 5)
        self.assertTrue(core[18, 30])
        self.assertFalse(core[28, 58])
        self.assertTrue(np.all(margin[core]))
        self.assertGreater(margin.sum(), core.sum())

    def test_skip_existing_alarms_and_unavailable_model(self):
        self.assertIsNone(pitch.Pitch.learn(None, [], [], 42))
        model = pitch.Pitch(None, None, 5, 0.9, None, 0.8)
        prior = np.ones(self.shape, bool)
        self.assertTrue(all(x is prior for x in model.options(None, prior)))

    def test_require_strictly_above_calibration(self):
        model = pitch.Pitch(None, None, 5, 0.75, None, 0.75)
        with (
            patch.object(
                pitch, "centered", return_value=[(self.p, self.coords, self.grid)]
            ),
            patch.object(pitch, "response", return_value=np.full((21, 66), 0.75, "f")),
        ):
            masks = model.options(None, np.zeros(self.shape, bool))
            self.assertFalse(any(m.any() for m in masks))
