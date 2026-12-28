import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_role_map import Roles, distinct, fit_roles, labels
from normal_parts.site_role_map_check import alignment


class RoleMapTest(unittest.TestCase):
    def setUp(self):
        region = np.zeros((80, 40), bool)
        region[10:70, 10:30] = True
        positions = (np.indices(region.shape)[0] - 10) // 20
        self.model = Roles(None, region, positions, 3, None, None, None, 1, 1.0, 0.3)
        self.evidence = (
            np.array([[20, 20], [20, 40], [20, 60]]),
            np.arange(3),
            np.array([True, False, True]),
        )

    def test_learn_unordered_groups(self):
        rng = np.random.default_rng(42)
        points = np.array([[0.0, -1.3], [0.0, 0.0], [0.0, 1.3]])
        train = np.stack(
            [
                rng.permutation(points) + rng.normal(0, 0.05, points.shape)
                for _ in range(75)
            ]
        )
        before = torch.get_rng_state()
        net = fit_roles(train, 42)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(distinct(labels(net, train)).all())
        self.assertFalse(distinct(np.array([1, 1, 2])))

    def test_role_names_are_arbitrary(self):
        ids = np.array([0, 0, 1, 2, 2])
        self.assertEqual(alignment(ids, (ids + 1) % 3, 3), 1)
        self.assertLess(alignment(ids, np.zeros_like(ids), 3), 1)

    def test_narrow_only_connected_compartment(self):
        prior = self.model.region.copy()
        prior[3, 3] = True
        with patch.object(self.model, "surplus", return_value=self.evidence):
            for m in self.model.options(None, prior):
                self.assertTrue(m[3, 3] and m[20, 20] and m[60, 20])
                self.assertFalse(m[40, 20])
                self.assertFalse((m & ~prior).any())
        self.assertTrue(prior[40, 20])

    def test_protect_local_and_whole_scene_alerts(self):
        local = self.model.region.copy()
        local[:49] = False
        with patch.object(self.model, "surplus", side_effect=AssertionError):
            for prior in (local, np.ones_like(local), np.zeros_like(local)):
                self.assertTrue(
                    all(m is prior for m in self.model.options(None, prior))
                )

    def test_no_surplus_keeps_prior(self):
        prior = self.model.region
        with patch.object(self.model, "surplus", return_value=None):
            self.assertTrue(all(m is prior for m in self.model.options(None, prior)))
        self.assertIsNone(Roles.learn(None, [], [], 42))
