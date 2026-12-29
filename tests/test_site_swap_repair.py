import unittest

import numpy as np
import torch

from normal_parts import site_swap_repair as repair


class RepairTest(unittest.TestCase):
    def setUp(self):
        self.bank = (
            np.random.default_rng(42)
            .dirichlet(np.ones(5), size=(12, 16, 16))
            .astype("f")
        )
        self.model = repair.Inventory.learn(self.bank[:8])

    def test_explicit_replacement_even_at_edges(self):
        x = self.bank[8:]

        def energy(grid):
            total = (grid - self.model.center).sum((1, 2))
            return ((total @ self.model.inverse) * total).sum(-1)

        values = repair.gains(self.model, x)
        for index, k in enumerate(repair.WIDTHS):
            for i, j in [(0, 0), (7, 8), (15, 12)]:
                region = np.s_[
                    max(0, i - k // 2) : i + k // 2 + 1,
                    max(0, j - k // 2) : j + k // 2 + 1,
                ]
                updated = x.copy()
                updated[(slice(None), *region)] = self.model.center[region]
                np.testing.assert_allclose(
                    values[index, :, 16 * i + j], energy(x) - energy(updated), atol=2e-4
                )

    def test_scale_by_nominal_area(self):
        x = self.bank[8:]
        scaled = repair.gains(self.model, x, per_cell=True)
        raw = repair.gains(self.model, x)
        for i, k in enumerate(repair.WIDTHS):
            np.testing.assert_allclose(scaled[i], raw[i] / (k * k))

    def test_weights_repeat_without_mutating_sources(self):
        x = self.bank.copy()
        pairs = [repair.examples(self.model, x, i) for i in range(2)]
        state = torch.get_rng_state()
        weights = repair.weights(pairs, 42, steps=10)
        np.testing.assert_array_equal(weights, repair.weights(pairs, 42, steps=10))
        np.testing.assert_array_equal(x, self.bank)
        torch.testing.assert_close(state, torch.get_rng_state())
        self.assertAlmostEqual(float(weights.sum()), 1, places=5)
        self.assertTrue((weights > 0).all())
