import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from role_shortage import Missing, Shortage, assignment, learn
from role_shortage_audit import evaluate


class ShortageTest(unittest.TestCase):
    def test_hidden_coordinates_do_not_affect_prediction(self):
        net = Missing(3)
        x = torch.randn(1, 3, 2)
        mask = torch.tensor([[True, False, True]])
        original = net(x, mask)
        x[:, 1] = 100
        torch.testing.assert_close(original, net(x, mask))
        torch.testing.assert_close(original, net(x.flip(1), mask.flip(1)))

    def test_assignment_uses_each_position_at_most_once(self):
        centers = np.array([[0, 0], [1, 0], [5, 0]])
        np.testing.assert_array_equal(
            assignment(centers, np.array([[0, 0], [0.1, 0]])), [False, False, True]
        )

    def test_training_repeatable(self):
        layouts = np.random.default_rng(42).random((8, 3, 2))
        a, b = [learn(layouts, 7, steps=4) for _ in range(2)]
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))

    def test_ignore_unaffected_inputs(self):
        roles = Mock()
        roles.count = 3
        roles.threshold = 0.5
        model = Shortage(roles, None)
        image = np.zeros((20, 30, 3), "B")
        self.assertEqual(model.options(image, 0), {})
        for count in (0, 3, 4):
            with patch("role_shortage.types.peaks", return_value=np.ones((count, 3))):
                self.assertEqual(model.options(image, 10), {})

    def test_reject_inconsistent_discovery(self):
        with self.assertRaises(ValueError):
            evaluate({"a": {"42": None, "7": []}}, 42, [])
