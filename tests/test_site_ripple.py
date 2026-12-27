import unittest

import numpy as np

from normal_parts.site_ripple import clusters, describe, select
from normal_parts.site_ripple_results import apply


class TestRipple(unittest.TestCase):
    def test_constant_surface(self):
        v = describe(np.full((80, 80, 3), 100, np.uint8))
        self.assertEqual(v.shape, (16, 16, 14))
        np.testing.assert_allclose(v[:, :, 3:12], 0, atol=0.01)

    def test_mass_can_outweigh_peak(self):
        f = np.zeros((20, 20), "f")
        self.assertEqual(clusters(f)[0], 0)
        f[1, 1] = 2
        f[9:12, 9:12] = 0.5
        mass, field = clusters(f)
        self.assertEqual(mass, 2.25)
        self.assertEqual(field[1, 1], 0)
        self.assertEqual(np.count_nonzero(field), 9)

    def test_scale_and_prior(self):
        self.assertFalse(select([0.7, 0.9, 1.04, 0.7], 0, 100))
        self.assertTrue(select([0.7, 0.9, 1.2, 0.7], 0, 100))
        self.assertFalse(select([0.7, 0.9, 1.2, 0.7], 10, 100))
        self.assertTrue(select([1.2, 1.4, 1.1, 1.3], 60, 100))
        self.assertFalse(select([1.2, 1.4, 1.1, 1.3], 50, 100))
        self.assertTrue(select([1.2, 0.5, 0.5, 0.3], 60, 20))
        self.assertFalse(select([1.2, 0.5, 1.2, 0.3], 60, 20))

    def test_replay_does_not_consult_overlap(self):
        rows = {"demo": {"a": [20, 0, 0], "b": [20, 0, 0]}}

        def rec(h):
            return [[], [1.2, 0.8, 0.6, 0.4], *([[h, 10]] * 6)]

        data = {"demo": {"a": rec(0), "b": rec(10)}}
        self.assertEqual(
            apply(rows, data)["demo"], {"a": [20, 0, 10], "b": [20, 10, 10]}
        )
        self.assertEqual(rows["demo"]["a"][2], 0)
