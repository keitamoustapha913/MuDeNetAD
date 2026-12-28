import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts import site_bend_rim as rim


class BendTest(unittest.TestCase):
    def setUp(self):
        self.pop = SimpleNamespace(radius=10, count=1)
        self.v = np.zeros((80, 128), dtype=np.float32)
        self.v[13:25] = 180

    def test_sector_wraps_across_zero(self):
        a = np.zeros(128)
        a[[126, 2]] = 1
        self.assertEqual(np.flatnonzero(rim.sector(a)).tolist(), [0, 1, 2, 126, 127])

    def test_missing_arc_does_not_change_fitted_radius(self):
        self.v[:, :32] = 0
        q, support = rim.circle(self.v)
        np.testing.assert_allclose(q, [13, 0, 0], atol=1e-8)
        self.assertEqual(support.sum(), 96)

    def test_inward_motion_needs_neural_evidence(self):
        self.v[:, :16] = np.roll(self.v[:, :16], -5, axis=0)
        self.assertGreater(rim.contraction(self.v, np.ones(128)), 3)
        self.assertEqual(rim.contraction(self.v, np.zeros(128)), 0)

    def test_scaled_annulus(self):
        mask = rim.small_mask(
            (50, 50), (20, 20), np.roll(self.v, -6, axis=0), 7, self.pop
        )
        self.assertFalse(mask[20, 20])
        self.assertTrue(mask[20, 32])
        self.assertFalse(mask[20, 41])
        self.assertIsNone(rim.small_mask((50, 50), (20, 20), self.v * 0, 7, self.pop))

    def test_no_inventory_or_no_contrast(self):
        self.assertIsNone(rim.Bend.learn(None, [], [], 42))
        blank = self.v[None, None] * 0
        self.assertIsNone(rim.Bend.fit(self.pop, blank, blank, 42))

    def test_leave_large_alarm_alone(self):
        m = np.ones((30, 30), bool)
        model = rim.Bend(self.pop, None, 0, 0, None, 0, 0, 0, (13, 25))
        self.assertTrue(all(x is m for x in model.options(None, m)))
