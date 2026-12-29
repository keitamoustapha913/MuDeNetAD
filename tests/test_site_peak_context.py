import unittest

import numpy as np

from normal_parts import site_peak_context as context


class PeakContextTest(unittest.TestCase):
    def test_shadow_preserves_input_and_has_known_support(self):
        image = np.full((96, 96, 3), 160, "B")
        a, target = context.shadow(image, np.random.default_rng(42))
        self.assertTrue((image == 160).all())
        self.assertLess(a[target > 0].mean(), 160)
        self.assertTrue((target == 0).any())

    def test_compares_at_same_location_and_requires_same_item(self):
        a = np.zeros((2, 48, 48), "f")
        b = a.copy()
        a[0, 24, 24] = 90
        b[1, 24, 24] = 45
        self.assertEqual(context.joint((a, b))[1], 0)
        a[1, 24, 24] = 27
        self.assertEqual(context.joint((a, b))[1], 3)
        pts = np.array([[24.0, 24.0], [72.0, 24.0]])
        val = [(a * 0, b * 0)]
        test = [(pts, (a, b)), (pts, (b, b)), (pts, (b, b))]
        rows = [(False, False, 0, 1, 0)] * 2 + [(False, False, 8, 1, 1)]
        target = np.zeros((48, 96), bool)
        target[24, 72] = True
        out = context.review(val, test, rows, 24, target.shape, lambda i: target)
        self.assertEqual(out["joint_strength"][0][4], 1)
        self.assertEqual(out["peak_context"][0], rows[0])
        self.assertEqual(out["peak_context"][1][4], 1)
        self.assertEqual(out["peak_context"][2], rows[2])

    def test_no_assortment_keeps_incoming_results(self):
        rows = [(True, False, 0, 0, 0)]
        out = context.extend(None, {7: {"item_injury": rows}}, {}, {})
        for key in context.METHODS:
            self.assertEqual(out[7][key], rows)
