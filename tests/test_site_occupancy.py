import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.site_occupancy import Occupancy, energy, inputs, train_net
from normal_parts.site_occupancy_results import review


class OccupancyTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[5, 10, 3], [25, 10, 1], [0, 0, -1]])
        self.shape = (23, 34)

    def test_offsets_use_nearest_retained_center(self):
        x = inputs(self.p, self.shape, 5)
        np.testing.assert_array_equal(x[0, 0, :2], [-1, -2])
        np.testing.assert_array_equal(x[2, 4, :2], [-1, 0])
        np.testing.assert_allclose(x[2, 4, 2:], [20 / 34, 10 / 34])

    def test_grid_interpolation_and_sign(self):
        net = torch.nn.Linear(4, 1, bias=False)
        net.weight.data[:] = torch.tensor([[0, 0, 34, 0]])
        e = energy(net, self.p, self.shape, 5)
        self.assertEqual(e.shape, self.shape)
        np.testing.assert_allclose(e[0, ::5], -np.arange(0, 34, 5), atol=1e-5)
        self.assertAlmostEqual(e[-1, -1], -30, places=4)

    def test_shape_uses_direction(self):
        y, x = np.indices(self.shape)
        a = (abs(y - 10) <= 2) & ((abs(x - 5) <= 6) | (abs(x - 25) <= 6))
        net = train_net([(a, self.p)], np.ones_like(a), 5, 7)
        e = energy(net, self.p, self.shape, 5)
        self.assertLess(e[10, 10], 0)
        self.assertGreater(e[15, 5], 0)

    def test_refine_matches_archived_decision(self):
        det = SimpleNamespace(locate=lambda im: (self.p[:, :2], self.p[:, 2]))
        net = torch.nn.Linear(4, 1)
        net.weight.data.zero_()
        net.bias.data.fill_(-2)
        model = Occupancy(
            det,
            np.ones(self.shape, bool),
            100,
            0,
            5,
            net,
            {"learned": 1},
            {"learned": 3},
        )
        im = np.zeros((*self.shape, 3), "B")
        im[2:4, 2:5, 1] = 255
        for size in (2, 3):
            old = np.zeros(self.shape, bool)
            old.flat[:size] = True
            rows = review(
                {"a": [10, 0, size]}, {"learned": {"a": [10, 5, 6]}}, "learned"
            )
            self.assertEqual(model.refine(im, old).sum(), rows["a"][2])
