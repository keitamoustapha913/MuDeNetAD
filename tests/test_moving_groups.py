import unittest

import numpy as np
import torch

from moving_groups import Appearance, Inventory, describe, exclusive, project
from moving_groups_control import samples


class MovingTests(unittest.TestCase):
    def test_equivariance_to_rearranging_cells(self):
        data, _ = samples(10, 55)
        net = Appearance.fit(data, 42, steps=5)
        before = net.assign(data)
        after = net.assign(np.roll(data, 3, axis=1))
        np.testing.assert_allclose(np.roll(before, 3, axis=1), after)
        np.testing.assert_allclose(before.sum(-1), 1, atol=1e-6)

    def test_exclusive_area_position_and_empty_group(self):
        values = np.array([[[[1.0], [2.0]], [[3.0], [4.0]]]], dtype="f")
        weights = np.array(
            [[[[0.7, 0.3, 0], [0.2, 0.8, 0]], [[0.8, 0.2, 0], [0.1, 0.9, 0]]]],
            dtype="f",
        )
        assignment = exclusive(weights)
        result = describe(values, assignment)
        np.testing.assert_allclose(result[0, :, 0], [0.5, 0.5, 0])
        np.testing.assert_allclose(result[0, :, 1], [2, 3, 0])
        np.testing.assert_allclose(result[0, :, 3], [0, 0.5, 0])
        self.assertTrue(np.isfinite(result).all())

    def test_target_is_hidden_per_row(self):
        net = Inventory(3, 6)
        x = torch.randn(5, 3, 6)
        target = torch.tensor([0, 2, 1, 1, 2])
        original = net(x, target)
        x[torch.arange(5), target] += 100
        torch.testing.assert_close(original, net(x, target))

    def test_projection_follows_query_membership_at_fixed_threshold(self):
        weights = np.array([[[[1, 0], [0, 1]]], [[[0, 1], [1, 0]]]])
        valid = np.array([[1.0, 2.0], [2.0, 1.0]])
        query = np.array([[3.0, 2.0], [3.0, 2.0]])
        np.testing.assert_array_equal(
            project(weights, valid, query), [[[1, 0]], [[0, 1]]]
        )
