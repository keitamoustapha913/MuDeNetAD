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
