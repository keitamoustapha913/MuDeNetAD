import unittest

import numpy as np
import torch

from masked_ablation import direct
from masked_ablation_audit import match
from masked_excess import maps
from masked_inventory import Context, inventory
from masked_spatial import Spatial


class AblationTests(unittest.TestCase):
    def test_consumes_same_positions_with_or_without_compression(self):
        data = torch.rand(6, 16, 64, 6)
        order = direct(data, 7)
        self.assertTrue(torch.equal(order, direct(data, 42)))
        self.assertTrue(torch.equal(order.sort().values, torch.arange(1024)))

    def test_permutation_leaves_position_control_unchanged(self):
        labels = torch.randint(32, (5, 16, 64))
        order = torch.randperm(1024)
        moved = labels.flatten(1)[:, order].reshape_as(labels)
        a = Spatial(labels)(Context(inventory(labels)), labels)
        model = Context(inventory(moved))
        b = Spatial(moved)(model, moved, inverse=order.argsort())
        np.testing.assert_array_equal(a[:, 1], b[:, 1])
        np.testing.assert_array_equal(
            b[:, 0], maps(model, moved, inverse=order.argsort())[:, 0]
        )

    def test_null_context_yields_position_model(self):
        labels = torch.randint(32, (3, 16, 64))
        net = Context(inventory(labels))
        with torch.no_grad():
            net.decoder.zero_()
        scores = Spatial(labels)(net, labels)
        np.testing.assert_allclose(scores[:, 1], scores[:, 2], atol=2e-6)

    def test_changed_context_rejected(self):
        prior = ["p", 7, 1, 1, [], [1, 2], {"context": [2]}]
        with self.assertRaises(ValueError):
            match([prior], [prior], 1)
