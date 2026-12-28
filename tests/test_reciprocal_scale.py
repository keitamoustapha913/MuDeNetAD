import unittest

import numpy as np
import torch

from normal_parts import reciprocal_scale as scale


class ScaleTest(unittest.TestCase):
    def test_middle_color_ignores_neighbors_and_gray_level(self):
        grid = np.zeros((3, 8, 24, 3), np.uint8)
        gap = np.zeros(grid.shape[:3], bool)
        gap[:, :, 4:20] = True
        grid[:, 3, 4:20, 1] = 180
        grid[1, :, :8, 0] = 255
        grid[1, :, 16:, 0] = 255
        grid[2] += 40
        colors = scale.appearance(grid, gap, 60)
        np.testing.assert_allclose(colors[1:], colors[[0, 0]], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(colors, axis=1), 1)
        self.assertFalse(scale.appearance(grid, ~np.ones_like(gap), 60).any())

    def test_learn_relationship_and_preserve_random_state(self):
        colors = np.tile(np.eye(3, dtype="f"), (25, 1))
        heights = colors @ np.array([6, 14, 9])
        target = np.repeat(
            np.stack([heights * 10, np.full(len(heights), 10), heights], 1)[:, None],
            2,
            axis=1,
        )
        state = torch.get_rng_state()
        y = scale.predict(colors, target[:-3], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_allclose(y[-3:, 2], heights[-3:], atol=0.05)
        # Reversing the learned order should reverse the expected sizes.
        z = scale.predict(colors, target[:-3][::-1].copy(), 42)
        np.testing.assert_allclose(z[-3:, 2], heights[-3:][::-1], atol=0.05)

    def test_size_change_keeps_attachment_and_marks_edges(self):
        f = np.array([[80, 5, 10, 8, 10]] * 2, "f")
        gap = np.zeros((21, 32), bool)
        gap[:, 10:22] = True
        c = np.zeros_like(gap, dtype="f")
        self.assertIsNone(scale.outline(f, 6, gap, c, 60))
        c[10, 10:22] = 180
        small = scale.outline(f, 6, gap, c, 60)
        large = scale.outline(f, 14, gap, c, 60)
        self.assertTrue(small[10, 15] and large[10, 15])
        self.assertFalse(small[10, 5] or large[10, 5])
        self.assertTrue(small[6, 5] and not large[6, 5])
        self.assertTrue(large[3, 5] and not small[3, 5])

    def test_no_override_when_ineligible(self):
        grid = np.zeros((16, 12, 24, 3), np.uint8)
        grid[:, 6, :, 0] = 200
        gap = np.ones(grid.shape[:3], bool)
        feat = np.ones((16, 2, 5), "f")
        feat[12:, :, 4] = 10
        prior = np.full((4, 12, 24), 0.4, "f")
        for _, maps in scale.compare(
            grid, gap, grid.max(3), 60, feat, 10, 12, np.zeros(4, bool), prior, 7
        ):
            np.testing.assert_array_equal(maps, prior)
