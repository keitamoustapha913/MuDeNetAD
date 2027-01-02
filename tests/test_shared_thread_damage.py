import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import shared_thread_damage as td
from normal_parts.shared_repeat_pose import Pose


class ThreadDamageTests(unittest.TestCase):
    def setUp(self):
        self.crop = np.zeros((33, 184), "B")
        self.pose = Pose(0.8, np.array([50, 55], "f"), np.array([0, 1], "f"), self.crop)
        self.blank = np.zeros((240, 120), bool)
        self.check = td.Damage(None, Mock(), Mock(), (1, 2))

    def test_features_use_signed_differences(self):
        self.crop[:, 50:] = 255
        x = td.features(self.crop)
        self.assertEqual(x.shape, (132, 184))
        self.assertLess(x[33, 49], 0)
        self.assertGreater(x[33, 50], 0)
        self.assertTrue(np.all(x[-33:, 49] > 0))

    def test_chips_reproducible_without_modifying_input(self):
        for pixels in (True, False):
            pairs = [
                td.edit(self.pose, 100, np.random.default_rng(42), pixels=pixels)
                for _ in range(2)
            ]
            for a, b in zip(*pairs, strict=True):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(pairs[0][1].shape, (24 if pixels else 2, 184))
            if pixels:
                y = pairs[0][1]
                self.assertTrue(y.any())
                self.assertFalse(y[:, :32].any() or y[:, 116:].any())
        self.assertFalse(self.crop.any())

    def test_projection_preserves_rotation_and_origin(self):
        mask = np.zeros_like(self.crop)
        mask[16, 16] = mask[18, 26] = 1
        pred = td.project(self.pose, mask, self.blank.shape)
        self.assertEqual(pred.sum(), 2)
        self.assertTrue(pred[55, 50] and pred[65, 48])

    def test_segmenter_keeps_only_anchored_component_and_restores_side(self):
        output = torch.zeros(1, 24, 184)
        output[0, 4:7, 41:44] = 1
        output[0, 10, 75] = 1
        net = Mock(return_value=output)
        a = td.outline(net, self.crop, 0, 42)
        self.assertEqual(a.sum(), 9)
        np.testing.assert_array_equal(td.outline(net, self.crop, 1, 42), a[::-1])
        self.assertFalse(td.outline(net, self.crop, 0, 43 + 1).any())

    def test_shallow_or_unsupported_outlines_are_rejected(self):
        patchmask = np.zeros_like(self.crop)
        patchmask[:8, 70] = 1
        with patch.object(td, "texture", return_value=[88, 0.5]):
            self.assertFalse(td.supported(self.crop, patchmask, 70))
            patchmask[14, 70] = 1
            self.assertTrue(td.supported(self.crop, patchmask, 70))
        self.assertFalse(td.supported(self.crop, patchmask, 70))

    def test_baseline_detection_skips_all_new_work(self):
        self.blank[1, 2] = True
        with patch.object(td.strip, "strips", side_effect=AssertionError):
            self.assertIs(self.check.options(None, self.blank)["joint"], self.blank)
        self.assertIsNone(td.Damage.learn(None, [], [], 42))
        self.assertIsNone(
            td.Damage.learn(SimpleNamespace(ends=(40, 100)), [], [self.crop], 42)
        )

    def test_report_controls_and_live_prediction_are_distinct(self):
        m = np.zeros_like(self.crop)
        m[4:20, 70] = 1
        with (
            patch.object(td, "warning", return_value=(3, 0, 70)),
            patch.object(td, "outline", return_value=m),
            patch.object(td, "repeating", return_value=True),
        ):
            results = self.check.decide([(self.pose, 100)], self.blank)
        self.assertTrue(results["texture"].any())
        self.assertTrue(results["unchecked"].any())
        self.assertFalse(results["joint"].any())
        self.assertFalse(self.blank.any())
