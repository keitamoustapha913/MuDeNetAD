import unittest
from unittest.mock import patch

import torch

from normal_parts.shared_patch_contour import compare, decode, shape_features
from normal_parts.shared_tally_gate import gate, scale_maps


class ContourTests(unittest.TestCase):
    def test_features_do_not_mix_photos(self):
        x = torch.rand(4, 24, 24, generator=torch.Generator().manual_seed(7)) + 0.1
        z = shape_features(x)
        torch.testing.assert_close(z[:1], shape_features(x[:1]))
        torch.testing.assert_close(z[..., 1].amax((1, 2)), torch.zeros(4))
        torch.testing.assert_close(
            z[..., 2].flatten(1).median(1).values, torch.zeros(4)
        )

    def test_learned_mask_finds_simulated_region(self):
        x = torch.ones(8, 24, 24)
        x[:, 3:9, 7:13] = 100
        expected = x > 1
        got = decode(x, expected.flatten(1), x[:1], 7)
        self.assertTrue(got[0, 5, 10])
        self.assertFalse(got[0, -1, -1])

    @patch("normal_parts.shared_patch_contour.decode")
    def test_alarm_and_outline_are_independent(self, mock):
        x = torch.ones(32 + 40 + 2, 24, 24)
        x[32:-2, :, 0] = 4
        x[-2, 5, 5] = 10
        x[-1, :4, :4] = 8
        mock.return_value = torch.zeros_like(x[-2:], dtype=torch.bool)
        d = {name: out for name, _, out in compare(x, x[:2], None, 40, 7)}
        self.assertEqual(len(d), 6)
        score = scale_maps(x, 32)[32:]
        expected = gate(score, score.flatten(1).amax(1), 40)
        torch.testing.assert_close(d["peak_fixed"], expected)
        for key in ("relative", "fixed", "learned"):
            torch.testing.assert_close(d["peak_" + key][1], d["mass_" + key][1])
        self.assertTrue(d["peak_learned"][2][0, 5, 5])
        self.assertFalse(d["mass_learned"][2][0].any())
        self.assertEqual(d["mass_learned"][2][1].sum(), 16)
