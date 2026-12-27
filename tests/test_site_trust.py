import unittest

import numpy as np
import torch

from normal_parts.site_trust import Gate, Risk, Trust, context
from normal_parts.site_trust_results import validate_routes


class TrustTests(unittest.TestCase):
    def setUp(self):
        self.points = np.array(
            [[[0, 0, 4], [0, 0, 3], [0, 0, -1]], [[0, 0, 2], [0, 0, 1], [0, 0, -2]]]
        )

    def test_spare_not_scored(self):
        np.testing.assert_array_equal(
            context(self.points), [[0, 4], [1, 3], [0, 2], [1, 1]]
        )

    def test_monotonicity(self):
        net = Risk()
        x = torch.randn(60, 2)
        self.assertTrue(torch.all(net(x + torch.tensor([0.1, 0])) >= net(x)))
        self.assertTrue(torch.all(net(x + torch.tensor([0, 0.1])) <= net(x)))

    def test_no_exceedances_and_all_exceedances(self):
        for flag in (True, False):
            g = Gate.learn(self.points, np.full(4, flag), 42)
            np.testing.assert_array_equal(g.accept(self.points), np.full(4, not flag))
        with self.assertRaises(ValueError):
            Gate.learn(self.points, np.ones(2, bool), 7)

    def test_training_and_rank_ablation(self):
        y = np.array([False, True, False, True])
        points = self.points.copy()
        points[:, :, 2] = 1
        before = torch.random.get_rng_state()
        trained = Gate.learn(points, y, 42)
        np.testing.assert_array_equal(trained.accept(points), ~y)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        ablated = Gate.learn(points, y, 42, False)
        self.assertEqual(len(set(ablated.accept(points))), 1)

    def test_prior_preserved(self):
        a = np.eye(2, dtype=bool)
        self.assertIs(Trust(None, {}).refine(None, a), a)

    def test_reject_unsupported_overlap(self):
        with self.assertRaises(ValueError):
            validate_routes(
                {"x": {"primary": {"k": [5, 4, 4]}}},
                {"x": {"primary_open": {"k": [5, 3, 4]}}},
            )
        with self.assertRaises(ValueError):
            validate_routes({"x": None}, {"x": {}})
