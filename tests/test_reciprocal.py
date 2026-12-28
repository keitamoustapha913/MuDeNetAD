import unittest

import numpy as np
import torch

from normal_parts.bridge import discover
from normal_parts.reciprocal import discover_axis, regions, skill


class ReciprocalTest(unittest.TestCase):
    def test_pair_and_rotation(self):
        images = np.zeros((100, 64, 160, 3), np.uint8)
        colors = np.random.default_rng(4).integers(145, 255, (100, 1, 1))
        images[:, 16:48, 16:48, 2] = colors
        images[:, 16:48, 112:144, 2] = colors
        state = torch.get_rng_state()
        self.assertEqual(discover(images, 7)[1], 0)
        self.assertEqual(discover_axis(np.rot90(images, axes=(1, 2)), 7), 1)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        images[:, 16:48, 112:144, 2] = np.roll(colors, 1, axis=0)
        self.assertIsNone(discover(images, 7))

    def test_reject_unequal_and_multiple_parts(self):
        images = np.zeros((20, 16, 24, 3), np.uint8)
        images[:, :4, :4, 1] = 200
        images[:, :2, -2:, 1] = 200
        self.assertIsNone(regions(images))
        images[:, -4:, -4:, 1] = 200
        self.assertIsNone(regions(images))

    def test_constant_parts_are_uninformative(self):
        x = np.ones((20, 2, 6), dtype="f")
        np.testing.assert_array_equal(skill(x[:16], x[16:], 42), [0, 0])

    def test_held_out_mismatches(self):
        values = np.random.default_rng(42).normal(size=(120, 1, 6)).astype("f")
        pairs = np.repeat(values, 2, axis=1)
        self.assertTrue((skill(pairs[:90], pairs[90:], 42) > 0).all())
        pairs[90:, 1] *= -1
        self.assertTrue((skill(pairs[:90], pairs[90:], 42) < 0).all())
