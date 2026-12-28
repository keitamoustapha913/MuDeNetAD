import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_missing_role import Missing, complete, fit, locate
from normal_parts.site_missing_role_check import hidden_errors


class MissingRoleTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((40, 80))
        region = (x >= 10) & (x < 70) & (y >= 10) & (y < 30)
        positions = np.where(region, (x - 10) // 20, -1)
        self.roles = SimpleNamespace(
            region=region,
            positions=positions,
            count=3,
            support=SimpleNamespace(cut=100, scale=10),
        )
        self.mean = np.array([[20.0, 20.0], [40.0, 20.0], [60.0, 20.0]])
        net = torch.nn.Linear(9, 6)
        with torch.no_grad():
            net.weight.zero_()
            net.bias.zero_()
        self.model = Missing(self.roles, self.mean, np.full(3, 0.5), (net, net))
        self.im = np.full((40, 80, 3), 200, "uint8")
        self.prior = np.zeros((40, 80), bool)
        self.prior[1, 2] = True

    def test_missing_middle_with_visible_neighbors(self):
        self.im[:, 10:30] = 30
        self.im[:, 50:70] = 30
        self.im[15, 33] = 30
        with patch(
            "normal_parts.site_missing_role.centers", return_value=[(20, 20), (60, 20)]
        ):
            for name, m in zip(
                self.model.names, self.model.options(self.im, self.prior), strict=True
            ):
                self.assertTrue(m[20, 40])
                self.assertTrue(m[1, 2])
                self.assertFalse(m[15, 33])
                # Column 30 ties between centers 20 and 40. The nearest-center
                # controls assign that column to the first, visible center.
                self.assertEqual(m.sum(), 400 if name == "missing_partition" else 380)

    def test_require_coverage_loss_and_unique_roles(self):
        self.im[:] = 40
        with patch(
            "normal_parts.site_missing_role.centers", return_value=[(20, 20), (60, 20)]
        ):
            self.assertTrue(
                all(m is self.prior for m in self.model.options(self.im, self.prior))
            )
        with patch(
            "normal_parts.site_missing_role.centers", return_value=[(20, 20), (22, 18)]
        ):
            self.assertIsNone(locate(self.im, self.roles))

    def test_empty_group_uses_mean(self):
        with patch("normal_parts.site_missing_role.centers", return_value=[]):
            for m in self.model.options(self.im, self.prior):
                np.testing.assert_array_equal(m, self.prior | self.roles.region)

    def test_completion_cannot_see_hidden_coordinates(self):
        one = self.mean.copy()
        one[0] += 2
        seen = np.array([True, False, True])
        first = complete(self.model.models[0], self.mean, 10, one, seen)
        one[1] = 999
        second = complete(self.model.models[0], self.mean, 10, one, seen)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[seen], one[seen])

    def test_predict_correlated_positions_on_held_out_groups(self):
        rng = np.random.default_rng(42)
        delta = rng.normal(size=(120, 1, 2))
        train = np.broadcast_to(delta[:100], (100, 3, 2)).copy()
        before = torch.get_rng_state()
        self.model.models = (fit(train, 42, True), fit(train, 42))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        baseline, linear, neural = hidden_errors(
            self.model, self.mean + 10 * delta[100:]
        )
        self.assertLess(neural, baseline * 0.3)
        self.assertLess(linear, baseline)
