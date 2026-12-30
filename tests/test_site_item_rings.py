import unittest

import cv2 as cv
import numpy as np

from normal_parts import site_item_rings as rings


class ItemRingTest(unittest.TestCase):
    def setUp(self):
        self.crop = np.full((96, 96, 3), 150, "B")

    def test_isolated_center_only(self):
        self.assertIsNone(rings.outline(self.crop, 48, 48, 6))
        cv.circle(self.crop, (48, 48), 5, (20, 20, 20), -1)
        cv.circle(self.crop, (58, 48), 2, (10, 10, 10), -1)
        mask = rings.outline(self.crop, 48, 48, 6)
        self.assertTrue(mask[48, 48])
        self.assertFalse(mask[48, 58])
        self.assertEqual(mask.sum(), 81)
        self.assertTrue(
            any((y, x) == (48, 48) for _, y, x, _ in rings.candidates(self.crop))
        )

    def test_angular_origin_does_not_change_features(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, self.crop.shape, dtype="B")
        a = rings.rings(image, 20, 24, 12)[None]
        np.testing.assert_allclose(
            rings.describe(a), rings.describe(np.roll(a, 5, 2)), rtol=1e-6
        )

    def test_upsampled_items_cannot_trigger(self):
        bank = self.crop[None, None]
        selected = {0: (np.array([[48.0, 48.0]]), bank[0])}
        self.assertEqual(
            list(rings.review(bank, [bank[0]], selected, 9, (96, 96), 7)), []
        )

    def test_no_spare_required(self):
        points = np.array([[48.0, 48.0, 1.0]])
        a = rings.injury.crops(self.crop, points, 48, spare=False)
        b = rings.injury.crops(self.crop, np.vstack((points, points)), 48)
        np.testing.assert_array_equal(a, b)
