import unittest

import numpy as np
import torch

from normal_parts.role_motion import POLICIES, expand, movement, variable_pixels
from normal_parts.role_motion_results import audit
from normal_parts.role_ownership import METHODS


class MotionTest(unittest.TestCase):
    def test_constant_activity_does_not_expand(self):
        a = np.full((5, 10, 12), 0.3, dtype="f")
        self.assertFalse(variable_pixels(a, (20, 24)).any())
        a[0, :, :6] = 0.9
        change = variable_pixels(a, (10, 12))
        self.assertTrue(change[:, :6].all())
        self.assertFalse(change[:, 6:].any())

    def test_expansion_respects_each_baseline(self):
        a, b, c = np.eye(3, dtype=bool)
        results = expand((a, b, c), (c, a, b))
        for actual, expected in zip(
            results, (a, b, c, b | c, c | a, c | b), strict=True
        ):
            np.testing.assert_array_equal(actual, expected)

    def test_audit_fixed_decisions(self):
        def row(names):
            return {
                "limits": dict.fromkeys(names, 0.2),
                "images": {"logical/001": [9, {k: [5, 8, 0.1] for k in names}]},
            }

        old = row(METHODS)
        new = row(POLICIES)
        masks = new["images"]["logical/001"][1]
        masks["nearest_travel"] = [7, 10, 0.1]
        audit(new, old)
        for replacement in ([7, 9, 0.1], [4, 9, 0.1], [5, 8, 0.3]):
            masks["nearest_travel"] = replacement
            with self.assertRaises(ValueError):
                audit(new, old)

    def test_reproducible_learning(self):
        points = np.random.default_rng(42).normal(size=(20, 2, 2))
        state = torch.get_rng_state()
        nets = [movement(points, points.mean(0), torch.ones(2), 7) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for a, b in zip(nets[0].parameters(), nets[1].parameters(), strict=True):
            torch.testing.assert_close(a, b)
