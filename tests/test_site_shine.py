import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_exposure import Support
from normal_parts.site_shine import Shine, nearby, peak


class ShineTests(unittest.TestCase):
    def setUp(self):
        self.region = np.zeros((128, 160), bool)
        self.region[20:108, 40:148] = True
        self.support = Support(self.region, 64, 100)
        self.image = np.full((*self.region.shape, 3), 150, "B")

    def test_ridge_in_original_coordinates(self):
        self.image[45:85, 100:103] = 220
        score, (y, x) = peak(self.image, self.support)
        self.assertGreater(score, 0)
        self.assertTrue(45 <= y < 85 and 85 <= x <= 115)
        self.image[:, 100:] = 220
        self.assertLess(peak(self.image, self.support)[0], score / 10)

    def test_crop_edge_and_occlusion_cannot_wrap(self):
        self.image[:, 40:43] = 255
        self.assertEqual(peak(self.image, self.support)[0], 0)
        self.image[:, :] = 0
        self.image[40:56, 70:86] = 255
        self.assertEqual(peak(self.image, self.support), (0, None))

    def test_nearby_does_not_fill_gaps_or_select_background(self):
        mask = self.region.copy()
        mask[:, 70:73] = False
        mask[:, 100:115] = False
        expected = mask.copy()
        expected[:, 100:] = False
        np.testing.assert_array_equal(nearby(mask, (50, 71), 64), expected)
        self.assertFalse(nearby(mask, (50, 108), 64).any())

    def test_preserve_existing_and_require_above_limit(self):
        glint = Mock()
        model = Shine(self.support, 1, glint, None)
        with patch("normal_parts.site_shine.peak", return_value=(1, (45, 80))) as score:
            self.assertIs(model.predict(self.image, self.region), self.region)
            score.assert_not_called()
            empty = np.zeros_like(self.region)
            self.assertIs(model.predict(self.image, empty), empty)
            glint.options.assert_not_called()

    def test_unsupported_surface(self):
        self.assertIsNone(Shine.learn([], [], 42))
        photos = np.stack([self.image] * 2)
        with patch("normal_parts.site_shine.exposure.learn", return_value=None):
            self.assertIsNone(Shine.learn(photos, photos, 42))
