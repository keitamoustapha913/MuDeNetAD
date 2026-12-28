import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.site_cross_patch import Cross, crops, predict, spread
from normal_parts.site_cross_swaps import swaps


class Dummy(torch.nn.Module):
    def forward(self, x):
        # The response peak follows the sole bright row of the input.
        return 100 * x[:, :2, :, :1]


class CrossTests(unittest.TestCase):
    def test_only_the_other_patch_controls_a_prediction(self):
        x = np.zeros((2, 2, 48, 24, 3), np.uint8)
        x[:, 0, 10] = 255
        x[0, 1, 20] = 255
        x[1, 1, 35] = 255
        np.testing.assert_allclose(
            predict(Dummy(), x) * 48 - 0.5, [[20, 10], [35, 10]], atol=0.001
        )

    def test_swaps_allow_reversed_pairs(self):
        table = np.array([[0.2, 0.7], [0.8, 0.3]])
        np.testing.assert_array_equal(swaps(table, table, table), [2, 0, 2, 0, 2, 2])
        np.testing.assert_array_equal(
            swaps(table, table, table[::-1]), [2, 2, 2, 2, 2, 0]
        )

    def setUp(self):
        self.im = np.zeros((50, 140, 3), np.uint8)
        self.prior = np.zeros((50, 140), bool)
        self.prior[0, 0] = True
        self.boxes = [(10, 5, 20, 40), (110, 5, 20, 40)]
        self.base = Mock(
            axis=0,
            cut=100,
            pitch=8,
            width=3,
            heights=np.array([40]),
            pairs=[np.array([[0.2, 0.2], [0.8, 0.8]])],
        )
        self.base.orient.return_value = self.im
        self.base.options.return_value = {}
        self.model = Cross(self.base, Dummy(), 0.3, Dummy(), 100)

    def test_patches_face_inward(self):
        self.im[:, 30:110] = 255
        x = crops(self.im, self.boxes)
        self.assertEqual(spread(self.boxes), 100)
        self.assertEqual(x.shape, (2, 48, 24, 3))
        self.assertTrue((x[:, :, -1] == 255).all())
        self.assertFalse(x[:, :, 0].any())

    @patch("normal_parts.site_cross_patch.ends")
    def test_absence_only_affects_global_variants(self, ends):
        ends.return_value = []
        *local, a, b = self.model.options(self.im, self.prior)
        self.assertTrue(a.all() and b.all())
        for out in local:
            np.testing.assert_array_equal(out, self.prior)
        ends.return_value = self.boxes[:1]
        for out in self.model.options(self.im, self.prior):
            np.testing.assert_array_equal(out, self.prior)

    @patch("normal_parts.site_cross_patch.ends")
    @patch("normal_parts.site_cross_patch.sample")
    @patch("normal_parts.site_cross_patch.predict")
    def test_both_ends_must_disagree(self, predict_mock, sample, ends):
        ends.return_value = self.boxes
        sample.return_value = np.zeros((2, 48, 24, 3)), np.array([0.2, 0.8])
        for target, flag in [([0.2, 0.2], False), ([0.8, 0.2], True)]:
            predict_mock.return_value = np.array([target])
            out = self.model.options(self.im, self.prior)[4]
            self.assertEqual(out[25, 60], flag)
            self.assertEqual(out[0, 0], not flag)


class RotatedCheck(unittest.TestCase):
    def test_isolated_rotate_returns_original_coordinates(self):
        from pathlib import Path

        from normal_parts.site_cross_swaps import isolated

        root = Mock()
        root.glob.return_value = [Path("test/logical_anomalies/001.png")]
        truth = np.zeros((5, 8), bool)
        truth[1, 2] = True
        model = Mock()
        model.options.return_value = [np.rot90(truth)] * 7
        with (
            patch(
                "normal_parts.site_cross_swaps.read",
                return_value=np.zeros((5, 8, 3), np.uint8),
            ),
            patch("normal_parts.site_cross_swaps.load_mask", return_value=truth),
            patch("builtins.print") as output,
        ):
            isolated(model, root, rotate=True)
        self.assertEqual(model.options.call_args.args[0].shape, (8, 5, 3))
        self.assertEqual(output.call_count, 7)
        self.assertTrue(all(c.args[2][0] == 100 for c in output.call_args_list))
