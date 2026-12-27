import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.site_tab import Tab, align, channel, core, grow, sample, slices, stats


class TestTab(unittest.TestCase):
    def setUp(self):
        self.stack = np.zeros((4, 48, 64, 3), np.uint8)
        self.stack[:, 10:40, 12:35, 2] = 220
        self.stack[:, 15:22, 16:30, 2] = 140
        self.stack[0, 25:30, 14:20, 2] = 50

    def test_core_excludes_variable_and_less_colored_regions(self):
        mask = core(self.stack, 90)
        self.assertTrue(mask[12, 15])
        self.assertFalse(mask[17, 20])
        self.assertFalse(mask[26, 15])
        self.assertFalse(core(self.stack, 255).any())

    def test_connected_outline_only(self):
        mask = np.zeros((20, 20), bool)
        mask[4:8, 5:9] = True
        mask[10:13, 10:14] = True
        grown = grow(mask, (5, 6), 1)
        self.assertTrue(grown[5, 4])
        self.assertFalse(grown[11, 11])
        self.assertFalse(grow(mask, (1, 1), 2).any())

    def test_transform_returns_shifted_region(self):
        reference = channel(self.stack[1])
        moved = cv.warpAffine(
            self.stack[1], np.float32([[1, 0, 3], [0, 1, -2]]), (64, 48)
        )
        restored, mat = align(moved, reference)
        np.testing.assert_allclose(mat[:, 2], [3, -2], atol=0.2)
        self.assertLess(np.abs(channel(restored) - reference).mean(), 0.01)

    @patch("normal_parts.site_tab.ends")
    def test_opposite_ends_share_orientation(self, detect):
        detect.return_value = [(10, 8, 12, 24), (42, 8, 12, 24)]
        b = SimpleNamespace(heights=np.array([24]), depth=12, pitch=12, cut=100)
        im = np.zeros((40, 64, 3), np.uint8)
        im[:, 20] = im[:, 44] = 255
        first, second = slices(b, im)
        np.testing.assert_array_equal(first[2], second[2])

    def test_sampling_preserves_healthy_data(self):
        priors = [stats(self.stack)]
        before = self.stack.copy()
        x, y = sample(np.random.default_rng(42), priors, [self.stack])
        self.assertEqual(x.shape, (4, 32, 32))
        self.assertEqual(y.shape, (32, 32))
        np.testing.assert_array_equal(before, self.stack)

    def test_prior_warnings_are_preserved(self):
        prior = np.eye(2, dtype=bool)
        model = Tab(None, [], [], [], torch.nn.Identity(), np.zeros(3))
        self.assertIs(model.refine(None, prior), prior)
