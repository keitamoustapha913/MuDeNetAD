import unittest

import numpy as np
import torch

from masked_excess import grow, maps
from masked_excess_audit import verify
from masked_inventory import Context, fields, inventory


class ExcessTests(unittest.TestCase):
    def test_only_connected_support_grows(self):
        field = np.array([[5, 2, 0, 2], [0, 2, 0, 0]], "f")
        self.assertEqual(int(grow(field, 4, 1).sum()), 3)
        self.assertFalse(grow(field, 5, 1).any())

    def test_context_is_preserved(self):
        labels = torch.randint(32, (4, 16, 64))
        model = Context(inventory(labels))
        result = maps(model, labels)
        np.testing.assert_array_equal(result[:, 0], fields(model, labels)[:, 1])
        np.testing.assert_array_equal(result[:, 2], result[:, 3])
        self.assertGreaterEqual(result[:, 2:].min(), -1e-6)

    def test_rejects_growth_losing_hits(self):
        x = [1, 10, 5, 6, 1, 1, 0, 60, 1]
        prior = ["p", 7, 1, 2, [], [1, 1], {"context": {"g": x}}]
        groups = {
            name: {"g": x.copy()}
            for name in ("context", "grown", "excess", "excess_grown")
        }
        row = [*prior[:-1], groups]
        verify([row], [prior])
        groups["grown"]["g"][2] = 4
        with self.assertRaises(ValueError):
            verify([row], [prior])
