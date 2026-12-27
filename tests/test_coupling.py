import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.coupling import Coupling, footprint, select
from normal_parts.coupling_results import replay


class CouplingTests(unittest.TestCase):
    def test_window_from_variation_at_equal_mean(self):
        raw = np.full((4, 10, 20, 3), 100, dtype=np.uint8)
        raw[0, 2:7, 5:14] = 30
        raw[1, 2:7, 5:14] = 170
        y = np.array([True, True, False, False])
        self.assertTrue(footprint(raw, y)[2:7, 5:14].all())
        self.assertEqual(footprint(raw, y).sum(), 45)
        self.assertIsNone(footprint(raw[:2], np.array([True, False])))

    def test_joint_requires_confirmation_except_large_shift(self):
        limits = [4, 8]
        self.assertFalse(select([4, 8, 2], limits, "joint"))
        self.assertFalse(select([7, 3, -2], limits, "joint"))
        self.assertTrue(select([7, 3, 2], limits, "joint"))
        self.assertTrue(select([0, 17, -2], limits, "joint"))
        self.assertTrue(select([7, 3, -2], limits, "geometry"))
        self.assertTrue(select([4, 8, 2], limits, "appearance"))

    @patch("normal_parts.coupling.Bridge.learn", return_value=None)
    def test_unsupported_and_prior(self, learn):
        self.assertIsNone(Coupling.learn([], [], 7))
        prior = np.eye(10, dtype=bool)
        self.assertIs(Coupling().predict(None, prior), prior)

    def test_replay_preserves_prior_and_uses_union(self):
        rows = {"a": {"x": [10, 0, 0], "y": [10, 1, 1]}}
        proposal = [10, [[5, 1, 1], [9, 0, 3]], [[3, 5], [2, 4], [4, 8]]]
        data = {"a": {"limits": [4, 8], "images": {"x": proposal, "y": proposal}}}
        out = replay(rows, data, {"a"})
        self.assertEqual(out["a"], {"x": [10, 4, 8], "y": [10, 1, 1]})
        proposal[-1].pop()
        with self.assertRaises(ValueError):
            replay(rows, data, {"a"})
