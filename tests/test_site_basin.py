import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_basin import encode, field, fit, outline, project, simulated
from normal_parts.site_basin_check import validation


class TestBasin(unittest.TestCase):
    def setUp(self):
        self.cubes = np.full((4, 96, 96, 3), 128, np.uint8)

    def test_training_is_repeatable_and_keeps_source(self):
        first = list(simulated(self.cubes, 7))
        second = list(simulated(self.cubes, 7))
        self.assertEqual(len(first), 8)
        for (im, mask), (im2, mask2) in zip(first, second, strict=True):
            np.testing.assert_array_equal(im, im2)
            np.testing.assert_array_equal(mask, mask2)
            self.assertTrue(mask[20, 20])
            self.assertLess(im[20, 20].mean(), 128)
        self.assertTrue((self.cubes == 128).all())

    def test_validation_examples_share_the_known_center(self):
        for im, (x, y), mask in validation(self.cubes, 4):
            self.assertTrue(mask[y, x])
            self.assertEqual(mask.shape, im.shape[:2])
            self.assertLess(im[y, x].mean(), 128)

    def test_outline_keeps_image_coordinates(self):
        a = np.zeros((41, 41), bool)
        a[19:22, 19:22] = True
        mask = project(a, (52, 36), np.array([100.0, 100.0, 1.0]), 96, (170, 180))
        self.assertTrue(mask[77, 109])
        self.assertFalse(mask[109, 77])

    def test_fit_does_not_change_global_random_state(self):
        state = torch.get_rng_state()
        net = fit(self.cubes, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        patch = np.zeros((41, 41, 3), np.uint8)
        self.assertTrue(np.isfinite(encode(patch)).all())
        self.assertEqual(field(net, patch).shape, (41, 41))

    @patch("normal_parts.site_basin.field")
    def test_average_before_threshold(self, compute):
        predictions = np.full((2, 41, 41), -1.0)
        predictions[0, 20, 20] = 2
        compute.side_effect = predictions
        mask = outline(
            self.cubes[0], (35, 52), np.array([47.5, 47.5]), 48, (96, 96), [None, None]
        )
        self.assertTrue(mask[52, 35])
        self.assertEqual(mask.sum(), 1)
