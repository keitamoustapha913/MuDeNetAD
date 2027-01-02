import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import shared_protrusion as rim


class TestProtrusion(unittest.TestCase):
    def test_support_must_touch_same_component(self):
        f = np.zeros((20, 20), "f")
        f[1:6, 1:6] = 4
        f[12:17, 12:17] = 4
        g = np.zeros_like(f)
        g[2, 2] = 3
        g[9, 9] = 5
        row = rim.accepted(f, g, 2, 1)
        self.assertEqual(row["network"].sum(), 50)
        self.assertEqual(row["shape"].sum(), 2)
        self.assertEqual(row["joint"].sum(), 25)
        self.assertTrue(row["joint"][1:6, 1:6].all())

    def test_isolated_peak_and_ties_do_not_trigger(self):
        f = np.zeros((10, 10), "f")
        f[4, 4] = 9
        self.assertFalse(rim.accepted(f, f, 1, 0)["network"].any())
        self.assertFalse(rim.accepted(f, f, 0, 9)["joint"].any())

    def test_uniform_images_have_no_shape_signal(self):
        for v in (0.0, 1.0):
            c = np.full((20, 30, 2), v, "f")
            self.assertFalse(rim.shape(c).any())
            self.assertFalse(rim.edit(c, np.random.default_rng(42))[1].any())

    def test_edit_moves_sampled_color_into_background(self):
        c = np.zeros((64, 64, 2), "f")
        c[14:50, 14:50] = 1.7
        c[12:14] = 0.4
        original = c.copy()
        for soft in (True, False):
            edited, m = rim.edit(c, np.random.default_rng(42), soft)
            self.assertTrue(m.any())
            self.assertTrue((edited[m > 0] > c[m > 0]).all())
            np.testing.assert_allclose(
                edited[m == 0], c[m == 0], rtol=np.finfo(np.float32).eps
            )
        np.testing.assert_array_equal(c, original)

    def test_additions_are_local_and_preserve_earlier_pixels(self):
        z = np.zeros((80, 100), bool)
        z[10:50, 20:80] = True
        p = np.zeros_like(z)
        p[70, 90] = True
        check = rim.Check(z, None, 0, 0)
        im = np.zeros((*p.shape, 3), "B")
        with patch.object(
            check, "predict", return_value={"joint": np.ones((10, 15), bool)}
        ):
            result = check.options(im, p)
        np.testing.assert_array_equal(result["joint"], p | z)
        self.assertEqual(p.sum(), 1)
