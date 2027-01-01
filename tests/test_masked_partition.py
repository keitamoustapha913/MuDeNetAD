import unittest

import numpy as np
import torch

from masked_inventory import Context, fields, inventory
from masked_partition import cohesion, learned, shuffled, split
from masked_partition_audit import collect


class PartitionTests(unittest.TestCase):
    def test_exact_coverage_and_no_coordinate_input(self):
        data = torch.rand(6, 16, 64, 6)
        order = learned(data, 42, steps=2)
        self.assertTrue(torch.equal(order.sort().values, torch.arange(1024)))
        self.assertTrue(torch.equal(learned(data, 42, steps=2), order))
        self.assertAlmostEqual(cohesion(torch.arange(1024)), 28 / 31, places=6)
        self.assertLess(cohesion(shuffled(data, 42)), 0.1)

    def test_appearance_can_group_nonadjacent_positions(self):
        z = torch.arange(128) % 2
        order = split(z[:, None].float(), torch.arange(128))
        self.assertEqual(int(z[order[:64]].sum()), 0)
        self.assertEqual(int(z[order[64:]].sum()), 64)

    def test_recover_original_frame_before_smoothing(self):
        labels = torch.randint(32, (4, 16, 64))
        model = Context(inventory(labels))
        order = torch.stack([torch.randperm(64) + 64 * i for i in range(16)]).flatten()
        moved = labels.flatten(1)[:, order].reshape_as(labels)
        np.testing.assert_array_equal(
            fields(model, labels), fields(model, moved, inverse=order.argsort())
        )

    def test_require_matched_runs(self):
        r = ["p", 7, 20, 5]
        for rows in ([["a", 0.3, r]] * 2, [["a", 0.3, r], ["b", 0.4, ["p", 7, 20, 6]]]):
            with self.assertRaises(ValueError):
                collect(rows, [r], ("a", "b"))
