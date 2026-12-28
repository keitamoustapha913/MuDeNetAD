import unittest

import numpy as np
import torch

from normal_parts import reciprocal_position as rp


class PositionTest(unittest.TestCase):
    def setUp(self):
        self.grid = np.random.default_rng(42).integers(
            0, 255, (25, 10, 20, 3), dtype=np.uint8
        )

    def test_reflection_swaps_views(self):
        torch.testing.assert_close(
            rp.columns(self.grid[:, :, ::-1], 0), rp.columns(self.grid, 0).flip(1)
        )

    def test_no_evidence(self):
        data = np.zeros_like(self.grid)
        self.assertIsNone(rp.fit(data, data, 0, 42))

    def test_transpose_and_calibration(self):
        state = torch.get_rng_state()

        def fit(grid, axis):
            return rp.fit(grid[:20], grid[20:], axis, 7, steps=15)

        model = fit(self.grid, 0)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(model.masks(self.grid).any())
        transposed = self.grid.swapaxes(1, 2)
        other = fit(transposed, 1)
        np.testing.assert_allclose(
            model.measure(self.grid)[0], other.measure(transposed)[0], atol=1e-5
        )
        model.limit = other.limit = 0.01
        self.assertTrue(model.masks(self.grid).any())
        np.testing.assert_array_equal(
            model.masks(self.grid), other.masks(transposed).transpose(0, 2, 1)
        )

    def test_held_out_scores_are_independent(self):
        model = rp.fit(self.grid[:15], self.grid[15:20], 0, 42, steps=10)
        np.testing.assert_allclose(
            model.measure(self.grid[20:])[0],
            model.measure(self.grid)[0][20:],
            atol=1e-5,
        )
