import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_exposure import Support
from normal_parts.site_mixed import (
    Mixed,
    ScaleModel,
    choose_width,
    mixed_edit,
    responses,
)


class MixedTest(unittest.TestCase):
    def setUp(self):
        self.map = np.zeros((48, 48), "f")
        self.map[24, 24] = 1
        self.crop = np.full((96, 96, 3), 150, "uint8")

    def test_seeded_edit_matches_label(self):
        a, b = np.random.default_rng(59), np.random.default_rng(59)
        source = self.crop[::2, ::2].copy()
        for _ in range(12):
            im, label = mixed_edit(source, a)
            copy, truth = mixed_edit(source, b)
            np.testing.assert_array_equal(im, copy)
            np.testing.assert_array_equal(label, truth)
            np.testing.assert_array_equal(im[label == 0], source[label == 0])

    def test_limits_are_strict_and_per_scale(self):
        model = ScaleModel(None, responses(self.map), 0)
        self.assertEqual(model.decisions(self.map), (False, False, False))
        model.limits[0] = 0.9
        self.assertEqual(model.decisions(self.map), (False, True, True))

    def test_select_width_by_edited_overlap(self):
        net = torch.nn.Conv2d(7, 1, 1)
        logits = torch.full((1, 1, 48, 48), -10.0)
        logits[0, 0, 24, 24] = 10.0
        with (
            patch(
                "normal_parts.site_mixed.mixed_edit",
                return_value=(self.crop[:48, :48], self.map),
            ),
            patch.object(net, "forward", return_value=logits),
        ):
            self.assertEqual(
                choose_width(net, np.array([1.0, 0.1, 0.5, 0.5]), [self.crop]), 1
            )

    def test_comparisons_start_from_same_mask(self):
        empty = np.zeros((96, 96), bool)
        model = Mixed(
            Support(~empty, 32, 100),
            (ScaleModel(None, np.ones(4), 0), ScaleModel(None, np.full(4, 0.8), 0)),
        )
        with (
            patch(
                "normal_parts.site_mixed.crops", return_value=[((48, 48), self.crop)]
            ),
            patch("normal_parts.site_mixed.raw_maps", return_value=[self.map]),
        ):
            out = model.options(self.crop, empty)
        self.assertEqual(
            [bool(m.any()) for m in out], [False, False, False, False, True, True, True]
        )
        self.assertTrue(all(m is out[-1] for m in model.options(self.crop, out[-1])))

    def test_broad_outline_has_priority_over_mixed_warning(self):
        empty = np.zeros((96, 96), bool)
        scale = ScaleModel(None, np.zeros(4), 0)
        model = Mixed(Support(~empty, 32, 100), (scale, scale))
        left = np.zeros_like(self.map)
        left[18:30, 8:20] = 1
        right = left[:, ::-1].copy()
        with (
            patch(
                "normal_parts.site_mixed.crops", return_value=[((48, 48), self.crop)]
            ),
            patch("normal_parts.site_mixed.raw_maps", side_effect=[[left], [right]]),
        ):
            out = model.options(self.crop, empty)
        self.assertTrue(out[-2][48, 62])
        self.assertTrue(out[-1][48, 34])
        self.assertFalse(out[-1][48, 62])

    def test_unavailable_surface(self):
        self.assertIsNone(Mixed.learn(None, [], [], 42))
