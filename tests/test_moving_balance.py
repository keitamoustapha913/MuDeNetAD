import unittest

import torch

from moving_balance import decisions, fit, loss
from moving_balance_audit import audit


class BalanceTests(unittest.TestCase):
    def test_loss_prefers_consistent_diversity(self):
        stable = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]])
        self.assertLess(loss(stable), loss(torch.ones_like(stable) * 0.5))
        self.assertLess(loss(stable), loss(torch.eye(2)[:, None].expand(-1, 2, -1)))

    def test_generalizes_to_unordered_synthetic_sets(self):
        bank = torch.eye(3)[torch.tensor([[0, 1, 2]] * 24)]
        state = torch.get_rng_state()
        model = fit(bank, 42, steps=150)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        torch.testing.assert_close(model(bank), model(bank.flip(1)))
        seen = bank[:2].clone()
        seen[1, 0] = seen[1, 1]
        _, _, alerts, _ = decisions(model, bank, bank, seen)
        self.assertEqual(alerts.tolist(), [False, True])

    def test_audit_requires_all_discoveries(self):
        with self.assertRaises(ValueError):
            list(audit([], [], {"a": None}))
