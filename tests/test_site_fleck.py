import unittest

import numpy as np

from normal_parts.site_fleck import calibrate, distances, inner, propose, transform
from normal_parts.site_fleck_results import apply


class FeatureTests(unittest.TestCase):
    def test_zero_variance(self):
        bank = np.ones((5, 3), "f")
        q = np.ones((2, inner(20).sum(), 3), "f")
        out = distances(transform(bank), q, 1)
        self.assertEqual(out.shape, (1, 2, 48, 48))
        self.assertTrue((out == 0).all())

    def test_confidence(self):
        pts = np.array([[45, 35, 3.0], [0, 0, -1.0]])
        normal = np.ones((1, 48, 48), "f")
        limits = calibrate(normal[None], pts[None])

        def inspect():
            return propose(normal, pts, 24, (80, 90), limits)

        self.assertFalse(inspect().any())
        normal[0, 20:27, 20:27] = 6
        normal[0, 2:6, 2:6] = 10
        self.assertTrue(inspect()[35, 45])
        self.assertFalse(inspect()[15, 25])
        pts[0, 2] = 2
        self.assertFalse(inspect().any())

    def test_prior(self):
        prior = {"a": [10, 0, 0], "b": [5, 0, 2]}
        opts = {"a": [10, 5, 6], "b": [5, 4, 4]}
        self.assertEqual(apply(prior, opts), {"a": opts["a"], "b": prior["b"]})
        for v in ({}, {"a": [10, 5, 4], "b": [5, 0, 0]}):
            with self.assertRaises(ValueError):
                apply(prior, v)
