import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.shared_balance import (
    Balance,
    BalanceReview,
    balance,
    choose,
    excessmask,
    votes,
)


class BalanceTests(unittest.TestCase):
    def test_learn_unordered_groups(self):
        rng = np.random.default_rng(42)
        rows = np.stack([rng.permutation([-1.0, 1.0, 1.0]) for _ in range(48)])
        x = (rows + rng.normal(0, 0.01, rows.shape)).reshape(-1, 1)
        state = torch.get_rng_state()
        model = balance(x, 3, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        y = votes(model, x, 3)
        counts = (y > 0.5).sum(1)
        self.assertTrue((counts == counts[0]).all())
        self.assertIn(counts[0], (1, 2))
        bad = votes(model, np.ones((3, 1)), 3)
        self.assertNotEqual(int((bad > 0.5).sum()), counts[0])
        np.testing.assert_allclose(
            votes(model, x[::-1].copy(), 3), y[::-1, ::-1], atol=1e-6
        )

    def test_nearest_role(self):
        cell = np.ones((5, 10), bool)
        cell[0] = False
        frames = np.array([[[0, 0, 2], [0, 0, 2]], [[0, 0, 7], [0, 0, 2]]])
        im = np.zeros((5, 10, 3), "B")
        a = excessmask(im, frames, np.array([False, True]), cell)
        self.assertTrue(a[1:, 5:].all())
        self.assertFalse(a[:, :5].any())
        self.assertFalse(a[0].any())
        np.testing.assert_array_equal(
            excessmask(im, frames[::-1], np.array([True, False]), cell), a
        )

    def test_no_group(self):
        self.assertIsNone(Balance.learn([], [], 7))
        self.assertIsNone(choose(0, {"all": 1}))
        self.assertIsNone(choose(4, {"certain": 1}))
        self.assertEqual(choose(0, {"certain": 1}), "certain")

    def test_inference(self):
        prior, model = Mock(), Mock()
        old = np.eye(10, dtype=bool)
        prior.predict.return_value = old
        self.assertIs(BalanceReview(prior, model).predict(None), old)
        model.options.assert_not_called()
        model.options.return_value = [("certain", old)]
        prior.predict.return_value = np.zeros_like(old)
        self.assertIs(BalanceReview(prior, model).predict(None), old)
