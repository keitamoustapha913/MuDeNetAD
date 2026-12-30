import unittest

import numpy as np
import torch

from normal_parts import site_complement as cp


class ComplementTest(unittest.TestCase):
    def test_complement_preserves_whole_and_uses_same_partition(self):
        x = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8).repeat(2, 1, 1, 1)
        a, b = cp.paired(x, 4)
        torch.testing.assert_close(a + b, 16 * x.mean((2, 3)))
        torch.testing.assert_close(a[0], a[1])

    def test_equal_and_opposite_change_minimizes_loss(self):
        values = torch.arange(10, dtype=torch.float32)[:, None]
        self.assertAlmostEqual(cp.contrast(values, -values).item(), 0, places=5)
        self.assertGreater(cp.contrast(values, values), 3)
        self.assertTrue(torch.isfinite(cp.contrast(values * 0, values * 0)))

    def test_fixed_inventory_has_no_total_variance(self):
        fields = np.zeros((4, 1, 2, 2), "f")
        for i in range(4):
            fields[i, 0, i // 2, i % 2] = 1
        self.assertEqual(cp.balance_ratio(fields, 2)[0], 0)
        self.assertGreater(
            cp.balance_ratio(
                np.arange(4, dtype="f")[:, None, None, None] * np.ones_like(fields), 2
            )[0],
            3,
        )

    def test_training_is_repeatable_and_preserves_rng(self):
        x = (
            torch.arange(8 * 3 * 64 * 64, dtype=torch.float32).reshape(8, 3, 64, 64)
            / 10000
        )
        before = torch.random.get_rng_state()
        for mode in ({}, {"visible": True}, {"shuffled": True}):
            a, b = [cp.fit_density(x, 42, steps=2, **mode) for _ in range(2)]
            torch.testing.assert_close(a(x), b(x), rtol=0, atol=0)
        torch.testing.assert_close(before, torch.random.get_rng_state())

    def test_query_cannot_set_another_query_threshold(self):
        x = np.random.default_rng(42).normal(size=(12, 4, 32, 32)).astype("f")
        q = x[:5].copy()
        q[3, :, 4:8, 5:9] += 30
        first = cp.density_masks(x, q, 3)
        q[4] *= 100
        second = cp.density_masks(x, q, 3)
        np.testing.assert_array_equal(first[0], second[0])
        self.assertTrue(first[0, 2, 5, 6])

    def test_auc_handles_ties(self):
        self.assertEqual(cp.auc(np.zeros(4), np.array([False, True, True, False])), 0.5)
