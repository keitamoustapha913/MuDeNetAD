import unittest

import numpy as np
import torch

from context_annulus import compare, fit, neighbors
from context_annulus_report import results


class RingTest(unittest.TestCase):
    def test_ring(self):
        bank = torch.arange(25).view(1, 5, 5, 1)
        self.assertEqual(
            neighbors(
                bank, torch.tensor([0]), torch.tensor([2]), torch.tensor([2]), 2
            ).tolist(),
            [[0, 2, 4, 10, 14, 20, 22, 24]],
        )

    def test_repeat(self):
        bank = torch.arange(75, dtype=torch.float).view(3, 5, 5, 1)
        state = torch.get_rng_state()
        models = [fit(bank, 42, 1, steps=2) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        scores = compare(models, bank, bank[1], np.ones((5, 5), bool))
        np.testing.assert_array_equal(scores[0], scores[1])
        self.assertTrue((scores <= 1).all())

    def test_replay(self):
        rows = list(results())
        self.assertEqual(len(rows), 24)
        self.assertEqual({row[3] for row in rows}, {417, 418})
        self.assertEqual(max(row[4] for row in rows), 19)
        self.assertEqual(min(row[4] for row in rows if row[3] == 418), 1)
