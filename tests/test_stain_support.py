from unittest import TestCase

import numpy as np

from normal_parts.stain_support import encode, stain


class StainTests(TestCase):
    def test_synthetic_damage_leaves_clean_pixels_intact(self):
        image = np.full((64, 64, 3), 170, np.uint8)
        altered, target = stain(image, np.random.default_rng(42))
        self.assertTrue(np.all((target >= 0) & (target <= 1.000001)))
        np.testing.assert_array_equal(altered[target == 0], image[target == 0])
        self.assertTrue(np.any(altered[target > 0] != image[target > 0]))

    def test_color_encoding_separates_rarity_from_count_increase(self):
        image = np.full((2, 2, 3), 100, np.uint8)
        idx = np.array([[0, 1], [2, 3]])
        high = np.array([0, 5, 0, 5])
        current = np.array([0, 0, 4, 9])
        x = encode(image, idx, current, high)
        np.testing.assert_array_equal(x[:, :, :3], image)
        self.assertEqual(x[0, 0, 3], x[1, 0, 3])
        self.assertEqual(x[0, 0, 4], 0)
        self.assertEqual(x[0, 1, 4], 0)
        self.assertGreater(x[1, 0, 4], x[1, 1, 4])
