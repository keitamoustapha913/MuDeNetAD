import unittest
from unittest.mock import patch

import numpy as np

from context_ripple import Ripple, calibrate, describe, maps, outline, overlay, trace


class TestRipple(unittest.TestCase):
    def test_constant(self):
        im = np.full((100, 100, 3), 25, np.uint8)
        f = np.ones((6, 6), "f")
        self.assertFalse(outline(im, f, f).any())
        self.assertTrue(np.isfinite(describe(np.zeros((2, 48, 48)))).all())

    def test_phase_and_orientation(self):
        for axis in (0, 1):
            coords = np.indices((120, 120))[axis]
            z = 120 + 20 * np.cos(coords * np.pi / 3 + 0.7)
            im = np.repeat(z[:, :, None], 3, axis=2).astype("uint8")
            f = np.zeros((8, 8), "f")
            f[4, 4] = 2
            y, x, fy, fx, q = trace(im, f)
            self.assertAlmostEqual(abs((fy, fx)[axis]), 1 / 6)
            self.assertGreater(q[y, x], 0.5)

    def test_overlay(self):
        x = np.full((4, 48, 48), 45, np.uint8)
        a, b = [overlay(x, np.random.default_rng(42)) for _ in range(2)]
        np.testing.assert_array_equal(a, b)
        self.assertGreater(a.std(), 0)
        self.assertTrue((x == 45).all())

    def test_calibration(self):
        v = np.random.default_rng(1).normal(size=(8, 10, 10)).astype("f")
        ref, lim = calibrate(v)
        for f in v:
            self.assertTrue((maps(f, ref).max((1, 2)) <= lim).all())

    @patch("context_ripple.fields")
    def test_prior_and_cutoff(self, fields):
        prior = np.zeros((100, 100), bool)
        f = np.ones((6, 6), "f")
        obj = Ripple([], [(f * 0, np.ones(6))])
        fields.return_value = f[None]
        self.assertIs(obj.refine(None, prior), prior)
        prior[2, 2] = True
        self.assertIs(obj.refine(None, prior), prior)
        fields.assert_called_once()
