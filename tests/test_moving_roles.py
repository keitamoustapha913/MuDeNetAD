import unittest
from unittest.mock import Mock

import numpy as np
import torch

from moving_roles import MobileRoles, features, inventory


class TestRoles(unittest.TestCase):
    def test_many_roles(self):
        ids = torch.tensor([[0, 1, 2, 2], [2, 2, 0, 1], [1, 1, 2, 2]])
        expected, matches = inventory(ids, 8)
        self.assertEqual(expected.tolist(), [1, 1, 2, 0, 0, 0, 0, 0])
        self.assertEqual(matches, 2)
        np.testing.assert_array_equal(inventory(ids.flip(1), 8)[0], expected)

    def test_mirror(self):
        tiles = np.random.default_rng(42).normal(size=(3, 4, 24, 64)).astype("f")
        torch.testing.assert_close(features(tiles), features(tiles[:, :, ::-1].copy()))

    def test_routing(self):
        obj = MobileRoles()
        obj.inspector = Mock()
        obj.model = Mock(enabled=True, limit=1.0)
        obj.inspector.space.extract.return_value = (None, [])
        obj.inspector.predict.return_value = np.zeros((4, 4), bool)
        original = np.eye(4, dtype=bool)
        obj.model.measure.return_value = (1.0, ~original)
        self.assertIs(obj.review(None, original), original)
        obj.model.measure.return_value = (1.01, ~original)
        np.testing.assert_array_equal(obj.review(None, original), ~original)

    def test_archived_review(self):
        from moving_roles_report import controls, data, merge, report, summary

        for seed, hits in ((42, 89), (7, 92)):
            initial, mobile = data(seed)
            self.assertEqual(sum(map(len, initial.values())), 1568)
            self.assertEqual([p for p, d in mobile.items() if d], ["screw_bag"])
            self.assertEqual(len(controls(mobile, seed)), 341)
            for method, expected in (("shuffle", 52), ("calibrated", hits)):
                rows = merge(initial, mobile, seed, method, "exclusive")
                metrics = summary(report(rows)["products"]["screw_bag"])
                self.assertEqual(metrics[4], expected)
