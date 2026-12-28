import unittest

import numpy as np
import torch

from normal_parts import site_crease as c


class CreaseTest(unittest.TestCase):
    def setUp(self):
        self.m = np.zeros((80, 80), bool)
        self.m[5:25, 5:25] = True
        self.im = np.zeros((80, 80, 3), "B")

    def test_synthetic_pairs_are_reproducible(self):
        x = c.examples([self.im[:40, :40]], 7, 8)
        self.assertTrue(torch.equal(x, c.examples([self.im[:40, :40]], 7, 8)))
        self.assertTrue(torch.isfinite(x).all())
        self.assertEqual(x.shape, (8, 8, 40, 40))
        self.assertEqual(x[0, -1].sum(), 0)
        self.assertGreater(x[1, -1].sum(), 0)

    def test_connected_texture_stops_at_distance_limit(self):
        p = np.zeros_like(self.m, dtype="f")
        p[10:20, 25:65] = 0.9
        p[33:38, 10:15] = 1
        out = c.grow(self.m, p, 0.7, 20)
        self.assertTrue(out[15, 33])
        self.assertFalse(out[15, 48])
        self.assertFalse(out[35, 12])
        self.assertTrue(out[self.m].all())

    def test_bridge_requires_new_evidence(self):
        self.m[10:13, 10:13] = False
        self.assertTrue(np.array_equal(c.bridge(self.m, self.m, 11), self.m))
        a = self.m.copy()
        a[5:25, 28:35] = True
        b = c.bridge(self.m, a, 11)
        self.assertTrue(b[15, 26])
        self.assertFalse(b[11, 11])

    def test_exclude_bright_and_thin_warnings(self):
        model = c.Crease(None, 10)
        self.assertIs(model.options(self.im + 80, self.m)[0], self.m)
        self.m[8:] = False
        self.assertIs(model.options(self.im, self.m)[1], self.m)
        self.assertIsNone(c.Crease.learn(None, [self.im], 42))

    def test_roi_clips_at_top_left(self):
        self.assertEqual(self.m[c.roi(self.m, 10)].shape, (35, 35))
