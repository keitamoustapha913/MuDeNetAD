import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_patch_palette as palette


class PatchPaletteTests(unittest.TestCase):
    def setUp(self):
        self.base = np.full((96, 96, 3), 120, "B")
        self.limits = np.ones(2, "f")
        self.field = np.zeros((32, 32, 2), "f")

    def test_saturated_channels_remain_in_lookup(self):
        for color in ([255, 0, 255], [0, 255, 0], [0, 0, 255], [255, 0, 0]):
            self.base[:] = color
            ids = palette.indices(self.base, 7)
            self.assertTrue((ids >= 0).all())
            self.assertLess(ids.max(), 64 * 64 * 48)

    def test_normal_color_and_floor(self):
        banks = [palette.distances([self.base], k) for k in palette.SIZES]
        self.assertFalse(palette.fields(banks, self.base).any())
        np.testing.assert_array_equal(
            palette.calibrate(banks, [self.base]), [1.75, 1.75]
        )
        changed = self.base.copy()
        changed[:, :, 2] += 20
        self.assertTrue((palette.fields(banks, changed) > 0).all())

    def test_separate_peaks_are_insufficient(self):
        self.field[:8, :8, 0] = 4
        self.field[-8:, -8:, 1] = 4
        self.assertIsNone(palette.peak(self.field, self.limits))
        self.assertIsNotNone(palette.peak(self.field, self.limits, fine=True))
        self.assertEqual(
            set(palette.proposals(self.field, self.limits, {}, (96, 96))), {"fine_only"}
        )

    def test_at_limit_abstains(self):
        self.field[:] = 1
        self.assertEqual(palette.proposals(self.field, self.limits, {}, (96, 96)), {})

    def test_connected_outline_ignores_secondary_peak(self):
        self.field[5:15, 5:15] = 5
        self.field[21:29, 21:29] = 2
        net = torch.nn.Linear(10, 1)
        with torch.no_grad():
            net.weight.zero_()
            net.weight[0, 0] = 4
            net.bias.fill_(-3)
        out = palette.proposals(
            self.field, self.limits, {"pooled_patch": net}, (96, 96)
        )
        for name in ("coincident", "pooled_patch", "expanded"):
            self.assertTrue(out[name][30, 30])
            self.assertFalse(out[name][75, 75])

    def test_synthetic_examples_are_repeatable(self):
        banks = [palette.distances([self.base], k) for k in palette.SIZES]
        a = palette.samples([self.base], banks, self.limits, 42, count=8)
        self.assertGreater(len(a), 0)
        self.assertEqual(a.shape[1], 11)
        np.testing.assert_array_equal(
            a, palette.samples([self.base], banks, self.limits, 42, count=8)
        )

    def test_held_out_excludes_target(self):
        data = {"target": np.ones((4, 11)), "source": np.zeros((2, 11))}
        with patch.object(palette, "fit") as fit:
            palette.networks(data, "target", 7)
            np.testing.assert_array_equal(fit.call_args.args[0], data["source"])
        self.assertEqual(palette.networks({"target": data["target"]}, "target", 7), {})
