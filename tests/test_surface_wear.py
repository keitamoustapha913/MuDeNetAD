from unittest import TestCase

import numpy as np

from normal_parts.surface_wear import wear


class WearTests(TestCase):
    def test_uniform_background_has_no_target(self):
        image = np.zeros((64, 64, 3), np.uint8)
        out, target = wear(image, np.random.default_rng(42), 75)
        np.testing.assert_array_equal(out, image)
        self.assertFalse(target.any())

    def test_affected_pixels_follow_discovered_material(self):
        image = np.zeros((64, 64, 3), np.uint8)
        image[12:22, 10:55] = 150
        out, target = wear(image, np.random.default_rng(7), 75)
        self.assertTrue(target.any())
        self.assertFalse(target[image[:, :, 0] == 0].any())
        self.assertTrue(np.any(image[target > 0] != out[target > 0]))
        self.assertEqual(out.dtype, image.dtype)

    def test_component_finish_changes_one_visible_piece(self):
        from normal_parts.matte_component import matte

        image = np.zeros((64, 64, 3), np.uint8)
        image[8:24, 10:55] = 150
        image[40:56, 10:55] = 150
        altered, target = matte(image, np.random.default_rng(42), 75)
        self.assertEqual(target.sum(), 16 * 45)
        self.assertTrue(target[:32].any() != target[32:].any())
        self.assertLess(altered[target > 0].mean(), 150)
        for value in (0, 255):
            uniform = np.full_like(image, value)
            altered, target = matte(uniform, np.random.default_rng(42), 75)
            self.assertFalse(target.any())
            np.testing.assert_array_equal(altered, uniform)
