import unittest

import numpy as np

from normal_parts.site_delta import calibrate, codes, fit, proposals


class LocalContrastTest(unittest.TestCase):
    def setUp(self):
        self.clean = np.full((64, 64, 3), 100, np.uint8)
        self.bank = fit([self.clean])
        self.limits = calibrate(self.bank, [self.clean])

    def test_constant_offset(self):
        shifted = self.clean + 50
        for a, b in zip(codes(self.clean), codes(shifted), strict=True):
            np.testing.assert_array_equal(a, b)
        for f in proposals(self.bank, self.limits, shifted):
            np.testing.assert_allclose(f, 1)

    def test_small_colored_spot(self):
        im = self.clean.copy()
        im[28:36, 28:36] = (160, 60, 90)
        a, b, joint = proposals(self.bank, self.limits, im)
        np.testing.assert_allclose(joint, np.sqrt(a * b))
        for field in (a, b, joint):
            self.assertGreater(field.max(), 2)
            y, x = np.unravel_index(field.argmax(), field.shape)
            self.assertTrue(26 <= x <= 38 and 26 <= y <= 38)

    def test_clipped_extreme_contrast(self):
        im = self.clean.copy()
        im[:] = 0
        im[30:34, 30:34] = 255
        for h in codes(im):
            self.assertGreaterEqual(h.min(), 0)
            self.assertLess(h.max(), 64**3)

    def test_need_normals(self):
        with self.assertRaises(ValueError):
            fit([])
        with self.assertRaises(ValueError):
            calibrate(self.bank, [])

    def test_require_unusual_color_and_familiar_contrast(self):
        from normal_parts.site_delta import accept

        self.assertFalse(accept(1, [0, 0, 0, 0, 1]))
        self.assertFalse(accept(2, [0, 0, 0, 0, 0.09]))
        self.assertTrue(accept(2, [0, 0, 0, 0, 0.1]))

    def test_live_preservation_and_replay(self):
        from normal_parts.site_delta import inspect
        from normal_parts.site_delta_results import apply

        m = np.eye(64, dtype=bool)
        im = self.clean.copy()
        im[28:36, 28:36] = (160, 60, 90)
        val = self.clean.copy()
        val[:, 32:] = 255
        pred = list(inspect([self.clean, val], [val], [im, im], [m, np.zeros_like(m)]))
        self.assertIs(pred[0], m)
        self.assertTrue(pred[1].any())
        row = [3, [12, 33], None, None, [0, 0, 0, 0, 0.2]]
        rows = {"demo": {"a": [20, 0, 0], "b": [20, 1, 1]}}
        data = {"demo": {k: [None, None, row] for k in ("a", "b")}}
        out = apply(rows, data)
        self.assertEqual(out["demo"], {"a": [20, 12, 33], "b": [20, 1, 1]})
        self.assertEqual(rows["demo"]["a"], [20, 0, 0])
