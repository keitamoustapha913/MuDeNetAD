import unittest

import numpy as np
import torch
from torch import nn

from normal_parts.shared_site_direction import bodies, compare, consensus, fit, measure


class DirectionTest(unittest.TestCase):
    def test_external_pixels_cannot_supply_direction(self):
        mask = np.zeros((12, 12), "f")
        mask[4:8, 4:8] = 1
        gray = np.full(mask.shape, 127, "B")
        a = bodies([(mask, gray, None)])
        gray[mask == 0] = 255
        torch.testing.assert_close(a, bodies([(mask, gray, None)]))

    def test_body_can_point_away_from_brighter_end(self):
        x = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        ends = torch.zeros(2, 2, 2, 9, 10)
        ends[:, 0] = 1
        net = nn.Sequential(nn.Flatten(), nn.Linear(180, 93))
        scores = measure(x, ends, nn.Identity(), net, net)
        np.testing.assert_array_equal(scores["visible_network"][1], [0, 0])
        np.testing.assert_array_equal(scores["body_network"][1], [1, 0])
        self.assertEqual(scores["body_network"][2].shape, (2, 9, 10))

    def test_strict_requires_same_part_above_both_maxima(self):
        val = {}
        values = {}
        for prefix in ("body", "visible"):
            for name, baseline, raw in (
                ("gray", 10, [10, 11, 12]),
                ("network", 2, [3, 1, 3]),
            ):
                key = prefix + "_" + name
                val[key] = (np.array([baseline]), None, None)
                values[key] = (np.array(raw), None, None)
        np.testing.assert_array_equal(
            compare(values, val)["body_strict"][0], [0, -1, 1]
        )

    def test_learn_from_visible_side_then_predict_from_body(self):
        ends = torch.zeros(2, 2, 2, 9, 10)
        ends[0, 0] = 1
        ends[1, 1] = 1
        x = torch.eye(2)
        net = fit(x, ends, 42, steps=40)
        torch.testing.assert_close(net(x).argmax(1), torch.arange(2))

    def test_consensus_requires_same_end_and_positive_margins(self):
        first = (np.array([2.0, 2.0, 2.0]), np.array([0, 1, 1]), np.array([True]))
        second = (np.array([3.0, 3.0, -1.0]), np.array([1, 1, 1]), None)
        score, flip, mask = consensus(first, second)
        np.testing.assert_array_equal(score, [-np.inf, 2.0, -1.0])
        np.testing.assert_array_equal(flip, first[1])
        np.testing.assert_array_equal(mask, first[2])
