import unittest

import numpy as np
import torch

from normal_parts import site_patch_inventory as inventory


class PatchInventoryTest(unittest.TestCase):
    def setUp(self):
        self.train = np.zeros((24, 4, 4, 6), "f")
        self.train[:, 0] = 100

    def test_move_preserves_inventory_but_changes_spatial_surprise(self):
        moved = np.roll(self.train[:1], 1, axis=1)
        normal, shifted = inventory.inventory(
            self.train, np.concatenate([self.train[:1], moved]), 2
        )
        self.assertGreater(shifted[0, 0, 0], normal[0, 0, 0])
        self.assertEqual(shifted[2:].count_nonzero(), 0)

    def test_missing_patch_is_projected_to_normal_position(self):
        query = self.train[:1].copy()
        query[0, 0, 0] = 0
        values = inventory.inventory(self.train, query, 2)[0]
        self.assertGreater(values[2, 0, 0], 0)
        self.assertLess(values[2, 0, 1], 0)
        for channel in (3, 5):
            self.assertGreater(values[channel, 0, 0], 0)
            self.assertEqual(values[channel, 1:].count_nonzero(), 0)

    def test_query_independence_and_constant_reference(self):
        x = self.train[:1]
        other = np.ones_like(x) * 55
        ref = np.zeros_like(self.train)
        single = inventory.inventory(ref, x, 4)
        together = inventory.inventory(ref, np.concatenate([x, other]), 4)
        torch.testing.assert_close(single, together[:1])
        self.assertTrue(torch.isfinite(together).all())

    def test_ablation_keeps_width_and_does_not_change_source(self):
        pair = torch.ones(3, 14, 4, 4)
        hist = torch.ones(3, 12, 4, 4)
        for level, channels in enumerate((0, 4, 8, 12)):
            x = inventory.inputs(pair, hist, level)
            self.assertEqual(x.shape, (3, 26, 4, 4))
            self.assertEqual(x[0, :, 0, 0].sum(), 14 + channels)
        self.assertTrue(hist.all())
        with self.assertRaises(ValueError):
            inventory.inputs(pair, hist, 4)
