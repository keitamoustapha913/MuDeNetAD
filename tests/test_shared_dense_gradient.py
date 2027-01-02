import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_dense_gradient as gradient
from normal_parts.shared_repeat_pose import Pose


class GradientTests(unittest.TestCase):
    def setUp(self):
        self.values = np.zeros((2, 184), "f")
        self.values[0, 32:70] = 30
        self.pose = Pose(
            1.0, np.array([16.0, 16.0]), np.array([1.0, 0.0]), np.zeros((33, 184), "B")
        )

    def test_color_profile_ignores_equal_brightness_changes(self):
        im = np.full((33, 184, 3), (10, 20, 40), "B")
        np.testing.assert_array_equal(gradient.profile(im), gradient.profile(im + 40))
        np.testing.assert_array_equal(gradient.view(im, self.pose), im)

    def test_only_interior_sections_affect_contrast(self):
        self.assertEqual(gradient.contrast(self.values, 100), 30)
        self.values[:, 120:] = 100
        self.assertEqual(gradient.contrast(self.values, 100), 30)
        self.assertGreater(gradient.contrast(self.values, 152), 30)

    def test_network_can_rank_sections_even_with_negative_logits(self):
        masks = dict(gradient.outline(self.values, 100, lambda x: x[:, :1] - 5))
        self.assertFalse(masks["network"].any())
        self.assertTrue(masks["split"][6:27, 32:70].all())
        self.assertEqual(masks["split"].sum(), 21 * 38)

    def test_separate_limits_keep_rare_short_part_change_visible(self):
        rows = [
            [(self.pose, 100, self.values / 3), (self.pose, 152, self.values * 2)],
            [(self.pose, 100, self.values)],
            [(self.pose, 100, self.values)],
        ]
        blank = np.zeros_like(self.pose.crop, bool)
        with patch.object(gradient, "train", return_value=lambda x: x[:, :1] - 5):
            limits, outputs = gradient.compare(rows, 1, 1, [blank, ~blank], 42)
        self.assertEqual(limits, {100: 10, 152: 60})
        self.assertFalse(outputs["global"][0].any())
        self.assertTrue(outputs["split"][0].any())
        self.assertTrue(outputs["split"][1].all())

    def test_training_preserves_rng_and_repeats(self):
        state = torch.get_rng_state()
        rows = [(self.values, 100), (self.values, 152)]
        first = gradient.train(rows, 7, steps=3)
        second = gradient.train(rows, 7, steps=3)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for a, b in zip(first.parameters(), second.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_perfect_miss_bound_keeps_partial_and_healthy_errors(self):
        from normal_parts.shared_dense_overlap_audit import audit

        left = np.array([True, False])
        right = ~left
        both = left | right
        rows = [
            ("miss", left, right),
            ("partial", left, both),
            ("healthy", left, ~both),
        ]
        self.assertEqual(
            list(audit(rows)),
            [
                "overlap 1 total 6 missed 1 removed 1 ceiling 66.667",
                "partial partial incorrect_pixels 1",
            ],
        )
