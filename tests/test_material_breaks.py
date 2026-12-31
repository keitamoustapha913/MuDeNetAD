from unittest import TestCase
from unittest.mock import patch

import numpy as np

from normal_parts import material_breaks as mb


class TestBreaks(TestCase):
    def test_gap_rotates_with_regions(self):
        left = np.zeros((90, 120), bool)
        left[12:80, 10:50] = True
        right = np.roll(left, 48, axis=1)
        gap = mb.separation([left, right])
        self.assertTrue(gap[40, 54])
        self.assertFalse((gap & (left | right)).any())
        self.assertTrue(
            np.array_equal(
                np.rot90(gap), mb.separation([np.rot90(left), np.rot90(right)])
            )
        )
        self.assertIsNone(mb.separation([left]))

    def test_peak_component_only(self):
        field = np.zeros((20, 20), "f")
        self.assertFalse(mb.outline(field).any())
        field[2:4, 3:6] = 4
        field[12:, 12:] = 3
        self.assertEqual(mb.outline(field).sum(), 6)

    def test_synthetic_repeat(self):
        p = np.full((40, 40, 3), 180, "B")
        a, t = mb.artificial(p, np.random.default_rng(42))
        b, u = mb.artificial(p, np.random.default_rng(42))
        self.assertTrue(np.array_equal(a, b) and np.array_equal(t, u))
        self.assertLess(a[t > 0.5].mean(), 180)

    def test_constant_healthy_and_prior(self):
        images = np.full((8, 60, 60, 3), 170, "B")
        left = np.zeros((60, 60), bool)
        left[:, 2:28] = True
        with (
            patch.object(mb, "compartments", return_value=(0, [left, left[:, ::-1]])),
            patch.object(mb, "learn", return_value=lambda x: x[:, 0]),
        ):
            check = mb.fit_images(images, images)
        blank = np.zeros_like(left)
        self.assertIs(check(images[0], blank), blank)
        self.assertIs(check(images[0], left), left)
