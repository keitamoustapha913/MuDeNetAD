import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.bridge_surface import support_color
from normal_parts.site_housing import Housing, dimensions


class TestHousing(unittest.TestCase):
    def setUp(self):
        self.b = SimpleNamespace(orient=lambda a: a, pitch=10, depth=25, cut=100)
        self.model = Housing(self.b, None, None, np.array([2, 4, 200]))
        self.im = np.zeros((80, 120, 3), "B")
        self.empty = np.zeros(self.im.shape[:2], bool)
        self.r = ((30, 40), (25, 32), 0)
        self.rects = [self.r, ((90, 40), (25, 32), 0)]

    def test_dimensions(self):
        center, w, h, ang = dimensions(((26, 42), (40, 20), 85))
        np.testing.assert_array_equal(center, [25, 41])
        self.assertEqual((w, h, ang), (20, 40, -5))

    def test_validation_requires_repeatable_pairs(self):
        self.assertIsNone(Housing.learn(None, [self.im], [self.im], 7))
        self.assertIsNone(
            Housing.calibrate(self.b, None, None, [(self.im, ([self.r], None))])
        )
        self.assertIsNone(
            Housing.calibrate(self.b, None, None, [(self.im, (self.rects, self.empty))])
        )
        self.assertIsNone(support_color(self.b, []))

    @patch("normal_parts.site_housing.surface.terminal", return_value={})
    @patch("normal_parts.site_housing.measure")
    def test_two_independent_estimates(self, measure, _):
        for v in ([3, 4, 50], [2, 5, 50], [3, 5, 50]):
            measure.return_value = [(np.array(v), (20, 25))]
            masks = self.model.review(self.im, self.empty, self.rects, None)
            self.assertFalse(masks[0].any())
            self.assertEqual(masks[-1][40, 30], v == [3, 5, 50])

    @patch("normal_parts.site_housing.surface.terminal", return_value={})
    @patch("normal_parts.site_housing.measure")
    def test_brightness_requires_empty_prior(self, measure, _):
        measure.return_value = [(np.array([0, 2, 210]), (40, 41))]
        masks = self.model.review(self.im, self.empty, self.rects, None)
        self.assertFalse(masks[1].any())
        self.assertTrue(masks[2][41, 40])
        prior = self.empty.copy()
        prior[1, 2] = True
        self.assertIs(self.model.review(self.im, prior, self.rects, None)[-1], prior)

    def test_boundary_does_not_spread_beyond_one_pixel(self):
        prior = self.empty.copy()
        prior[14:16, 25] = True
        prior[40, 50] = True
        outline = self.empty.copy()
        outline[16:36, 20:40] = True
        z = self.model.boundary(prior, outline)
        self.assertTrue(z[15, 25])
        self.assertFalse(z[14, 25])
        self.assertFalse(z[40, 50])
        self.assertFalse(outline[15, 25])
