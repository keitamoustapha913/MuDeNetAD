import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import live_shading
from normal_parts import surface_border as sb
from normal_parts.live_composition_check import palette_rows


class BorderTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((112, 112, 3), "B")
        self.im[48:64, 48:64] = 180
        self.mask = np.zeros((112, 112), bool)
        self.mask[35:77, 35:77] = True
        self.model = sb.Border(None, 2, 1)

    def test_require_both_boundary_classes_and_separation(self):
        self.assertIsNone(sb.cutoff([], [2]))
        self.assertIsNone(sb.cutoff([3], [2]))
        self.assertEqual(sb.cutoff([1, 2], [4, 5]), 3)

    def test_skip_missing_surround_and_correct_boundaries(self):
        for m in [
            np.ones_like(self.mask),
            np.zeros_like(self.mask),
            self.im[:, :, 0] > 0,
        ]:
            self.assertIs(self.model.refine(self.im, m), m)

    def test_keep_prediction_if_decoder_erases_everything(self):
        with patch.object(
            sb, "decode", return_value=np.zeros_like(self.mask)
        ) as decode:
            self.assertIs(self.model.refine(self.im, self.mask), self.mask)
            decode.assert_called_once()

    def test_synthetic_masks_and_training(self):
        import torch

        torch.set_num_threads(1)
        pairs = list(sb.examples([self.im], self.mask, 42, 10, True))
        self.assertTrue(
            all((g <= m).all() and g.sum() < m.sum() for _, _, g, m in pairs)
        )
        net = sb.learn(pairs, 0, 42)
        out = sb.decode(net, self.im, self.mask)
        self.assertTrue((out <= self.mask).all())

    def test_preserve_earlier_detector_in_live_and_replay(self):
        with (
            patch.object(live_shading.blemish, "region", return_value=self.mask),
            patch.object(live_shading, "fit_region") as fit,
            patch.object(sb.Border, "fit") as border,
        ):
            check = live_shading.fit([], [], 42, True)
            self.assertIs(check(self.im, self.mask), self.mask)
            fit.return_value.assert_not_called()
            check(self.im, np.zeros_like(self.mask))
            border.return_value.refine.assert_called_once()
        rows = {"p": {"k": (10, [[0, 0], [4, 5]])}}
        report = {"p": {"changes": {"42": {"k": [[10, 4, 5], [10, 4, 4]]}}}}
        palette_rows(rows, 42, report, rows)
        self.assertEqual(rows["p"]["k"][1][-1], [4, 5])
