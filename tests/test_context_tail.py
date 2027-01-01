import unittest

import numpy as np
import torch

from context_tail import erase, learn, visible


class TailTests(unittest.TestCase):
    def test_exact_column_targets(self):
        x = torch.randn(3, 9, 17)
        z, y = erase(x, torch.tensor([0, 5, 17]))
        torch.testing.assert_close(y.sum(1), torch.tensor([17.0, 12.0, 0.0]))
        torch.testing.assert_close(z[1, :, :5], x[1, :, :5])
        torch.testing.assert_close(z[2], x[2])

    def test_exclude_padded_extensions(self):
        mask = np.zeros((20, 20), bool)
        mask[9, 11:16] = True
        matrix = np.eye(2, 3)
        self.assertTrue(visible(mask, (30, 10, 50, 30), matrix))
        self.assertFalse(visible(mask, (30, 10, 42, 30), matrix))

    def test_shared_and_dense_outputs(self):
        bank = torch.randn(10, 9, 17)
        state = torch.get_rng_state()
        for shared in (False, True):
            self.assertEqual(
                learn(bank, 7, steps=2, shared=shared)(bank).shape, (10, 17)
            )
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
