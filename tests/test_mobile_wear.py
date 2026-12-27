import unittest

import numpy as np
import torch

from normal_parts.mobile_wear import (
    calibrate,
    choose,
    example,
    foreground,
    project,
    proposals,
    response,
    train,
)
from normal_parts.mobile_wear_results import replay


class TestWear(unittest.TestCase):
    def setUp(self):
        z = np.full((2, 49, 106, 3), 50, "B")
        self.expected = np.array([50, 80])
        for a, b in zip(z, self.expected, strict=True):
            a[16:33, :b] = [160, 195, 160]
        grid = np.float32([[[0, 0], [105, 0]], [[0, 48], [105, 48]]])
        self.row = (z, self.expected, 0, np.stack([grid, grid]))
        self.fg = foreground([self.row])
        self.field = np.zeros_like(self.fg, "f")
        self.cal = calibrate(
            [self.row], [(self.row, self.field)], self.fg, self.expected, 6
        )

    def test_artificial_attenuation(self):
        a = self.row[0][0]
        patch, mask = example(a, self.fg[0], np.random.default_rng(42))
        self.assertTrue(mask.any())
        self.assertFalse(mask[self.fg[0] == 0].any())
        self.assertLess(patch[mask > 0].mean(), a[mask > 0].mean())

    def test_fit(self):
        state = torch.random.get_rng_state()
        net, fg = train([self.row], 7, steps=1)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(response(net, fg, self.row).shape, self.field.shape)

    def test_projection(self):
        np.testing.assert_array_equal(
            project(self.fg[1], self.row[-1][1], (49, 106)), self.fg[1]
        )

    def test_typical_pair(self):
        args = self.fg, self.expected, 6, self.cal, (49, 106)
        self.assertFalse(proposals(self.row, self.field, *args)[1])
        self.field[1, 18:30, 36:45] = 1
        self.field[1, 18:30, 65:68] = 0.6
        evidence, opts = proposals(self.row, self.field, *args)
        self.assertTrue(opts["full"][24, 40])
        self.assertFalse(opts["full"][24, 67])
        areas = {k: int(v.sum()) for k, v in opts.items()}
        self.assertIsNone(choose(evidence, self.expected, 6, areas, 3 * areas["full"]))

    def test_dim_end(self):
        z, _, c, grid = self.row
        row = z, np.array([50, 51]), c, grid
        args = self.fg, self.expected, 6, self.cal, (49, 106)
        _, opts = proposals(row, self.field, *args)
        self.assertTrue(opts["full"][24, 70])
        z[1] = z[0]
        self.assertFalse(proposals(row, self.field, *args)[1])

    def test_replay_rejects_missing_masks(self):
        before = {"n": {"a": [0, 0, 0]}}
        rec = {
            "expected": [50, 80],
            "limits": [1, 1],
            "tolerance": 6,
            "images": {"a": [0, [2, 0, [50, 80]], {}]},
        }
        with self.assertRaises(ValueError):
            replay(before, {"n": rec})
