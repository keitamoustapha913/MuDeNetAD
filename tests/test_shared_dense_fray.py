import unittest

import numpy as np

from normal_parts.shared_dense_fray import features, grow


class EdgeTest(unittest.TestCase):
    def setUp(self):
        self.old = np.zeros((48, 48), bool)
        self.old[12:19, 10:21] = True
        self.bg = np.zeros_like(self.old)
        self.depth = np.full(self.old.shape, 15.0)
        self.score = np.zeros_like(self.depth)
        self.score[15:30, 12:16] = 1
        self.score[15:30, 30:36] = 1

    def extend(self):
        return grow(self.old, self.bg, self.depth, self.score, 0.9, 12)

    def test_only_connected(self):
        out = self.extend()
        self.assertTrue(out[self.old].all())
        self.assertTrue(out[29, 13])
        self.assertFalse(out[29, 31])

    def test_margin_and_background(self):
        self.depth[21:, :] = 12
        self.bg[:, 14:] = True
        out = self.extend()
        self.assertTrue(out[20, 13])
        self.assertFalse(out[21, 13])
        self.assertFalse(out[20, 15])

    def test_empty_warning(self):
        self.old[:] = False
        self.assertFalse(self.extend().any())

    def test_flat_features(self):
        im = np.full((50, 64, 3), 255, "B")
        x = features(im)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(x[:, :, 1:], 0, atol=0.0001)
