import unittest

import numpy as np
import torch

from normal_parts.shared_dense_spans import (
    conflict,
    grid,
    inspect,
    inventory,
    paint,
    sample,
    scan,
    train,
)


class SpansTest(unittest.TestCase):
    def test_inventory_learns_counts_and_ignores_outliers(self):
        rows = [
            [(35,), (36,), (82,)],
            [(35,), (35,), (83,)],
            [(35,), (35,), (82,), (59,)],
            [],
        ]
        sizes, counts = inventory(rows, 8)
        self.assertEqual(sizes.tolist(), [35, 82])
        self.assertEqual(counts, (2, 1))
        self.assertEqual(inventory([[(35,)], []], 8)[1], ())

    def test_directional_samples_train_and_scan(self):
        image = np.arange(128 * 128, dtype="B").reshape(128, 128)
        coords = grid(9, np.array([25, 40]))
        crops = sample(image, np.array([[20, 30], [70, 55], [63, 88]]), coords)
        state = torch.random.get_rng_state()
        net = train(crops[None], [{0: (359, 0), 1: (45, 1)}], 2, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        result = scan(net, crops)
        self.assertEqual(tuple(result.shape), (3, 72, 3))
        self.assertTrue(result.isfinite().all())

    def test_opposite_headings_mark_opposite_tips(self):
        row = np.array([5, 2, 1, 50, 50, 0, 10])
        right = paint((200, 200), row, 20, 40, 8)
        row[5] = 180
        left = paint((200, 200), row, 20, 40, 8)
        self.assertTrue(right[100, 150] and left[100, 50])
        self.assertFalse((right & left).any())

    def test_count_requires_material_and_size_requires_agreement(self):
        rows = np.tile(
            [
                [4.0, 4.0, 5.0, 20.0, 30.0, 0.0, 10.0],
                [3.0, 5.0, -4.0, 20.0, 65.0, 0.0, 10.0],
                [-5.0, -2.0, 1.0, 40.0, 80.0, 0.0, 10.0],
            ],
            (6, 1, 1),
        )
        rows[1:3, 1, 0] = -1
        rows[3, 1, 2] = 3
        rows[4, 2, :2] = 3
        rows[5] = np.nan
        prior = [np.zeros((200, 200), bool) for _ in range(5)]
        opts = dict(
            inspect(
                rows,
                np.array([1.0, 1.0, 0.5, 1.0, 1.0, 1.0]),
                [25, 40],
                1,
                prior,
                lambda i: np.ones((200, 200), bool),
            )
        )
        self.assertEqual(conflict(rows)[:4].tolist(), [-4, -4, -4, 3])
        self.assertTrue(opts["count"][0].all())
        self.assertEqual(
            [m.any() for m in opts["joint"]], [False, True, True, True, False]
        )
        self.assertFalse(any(m.any() for m in prior))
