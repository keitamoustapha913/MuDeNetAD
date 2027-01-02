import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_dense_residual import (
    centers,
    compare,
    distinct,
    pitch,
    surplus,
)


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.row = np.array(
            [[8, 4, 1, 8, 8, 0, 4], [5, 4, -1, 8, 24, 0, 4], [-1, 4, 1, 8, 40, 0, 4]],
            float,
        )
        self.field = np.zeros((12, 12, 4), dtype="f")
        self.field[:, :, 1] = np.pi / 2
        self.field[0, 2:6] = [5.2, 0, 0.2, 6]
        self.space = SimpleNamespace(radius=4, region=np.ones((64, 64), bool))
        self.empty = np.zeros((128, 128), bool)

    def test_pitch_comes_from_aligned_interiors(self):
        self.assertEqual(centers(self.field.shape)[0, 1].tolist(), [12, 8])
        self.assertEqual(pitch([self.field], [self.row], [24, 32], 4), (5, 6))
        self.field[:, :, 1] = np.pi / 2
        self.assertIsNone(pitch([self.field], [self.row], [24, 32], 4))

    def test_two_signals_and_empty_prior_required(self):
        rows = np.stack([self.row] * 5)
        rows[1:, 1, 0] = -5
        rows[3, 1, 0] = 6
        fields = np.stack([self.field] * 5)
        fields[2, 4, 4] = [5, 0, 0.2, 6]
        prior = [self.empty] * 3 + [np.eye(128, dtype=bool)]
        result = {
            name: (indices, out)
            for name, _, indices, out in compare(
                fields,
                rows,
                [[]] * 5,
                self.space,
                [24, 32],
                1,
                1,
                prior,
                lambda i: ~self.empty,
            )
        }
        self.assertEqual(result["endpoint"][0], [0, 1])
        self.assertEqual(result["texture"][0], [0, 2])
        self.assertEqual(result["joint"][0], [0])
        self.assertIs(result["joint"][1][-1], prior[-1])

    def test_duplicate_on_shorter_part_is_rejected(self):
        a, b = self.empty.copy(), self.empty.copy()
        a[:10, :20] = True
        b[:10, 15:25] = True
        self.assertFalse(distinct([a, b]))
        self.assertTrue(distinct([a, np.roll(b, 2, axis=1)]))

    def test_surplus_preserves_warning_on_overlapping_proposals(self):
        rows = np.stack([self.row] * 3)
        rows[1:, 2, 0] = 7
        rows[2, 2, 3:5] = rows[2, 0, 3:5]
        pairs = list(surplus(rows, 1, [24, 32], [self.empty] * 2))
        self.assertEqual(pairs[0][1], [0, 1])
        self.assertEqual(pairs[1][1], [0])
        self.assertIs(pairs[1][2][1], self.empty)
