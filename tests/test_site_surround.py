import unittest

import numpy as np

from normal_parts.site_surround import (
    limits,
    proposal,
    ring_features,
    scores,
    split_context,
)
from normal_parts.site_surround_results import fill


class SurroundTests(unittest.TestCase):
    def test_targets_excluded_from_input(self):
        a = np.zeros((2, 3, 9, 3), "f")
        x, y = split_context(a)
        a[:, :, 0] = 30
        u, v = split_context(a)
        np.testing.assert_array_equal(x, u)
        np.testing.assert_array_equal(v - y, 2)
        self.assertEqual(x.shape, (2, 81))

    def test_constant_reference(self):
        a = ring_features(np.full((96, 96, 3), 90, "B"))
        self.assertEqual(a.shape, (32, 32, 3, 9, 3))
        self.assertEqual(limits(scores([], a[None])), {3: 0, 5: 0, 7: 0})

    def test_local_support_and_confidence(self):
        a = np.zeros((1, 32, 32), "f")
        a[:, 13:19, 13:19] = 10
        p = np.array([[80.0, 80.0, 2.0], [10.0, 10.0, 0.0]])

        def mask(floor, t):
            return proposal(a, p, 64, (160, 160), {3: t}, floor)

        self.assertTrue(mask(1, 9)[80, 80])
        self.assertFalse(mask(3, 9).any())
        self.assertFalse(mask(1, 10).any())

    def test_protect_prior(self):
        r = {"a": [10, 0, 2], "b": [5, 0, 0]}
        opts = {"primary": {"a": [10, 10, 10], "b": [5, 0, 1]}}
        self.assertEqual(fill(r, opts, "primary"), {"a": r["a"], "b": [5, 0, 1]})
        with self.assertRaises(ValueError):
            fill(r, {"primary": {"b": [4, 1, 1]}}, "primary")
