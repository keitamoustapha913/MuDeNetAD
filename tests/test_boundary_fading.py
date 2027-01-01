import unittest

import numpy as np

from boundary_fading import fade


class FadingTest(unittest.TestCase):
    def test_control_matches_mean_opacity_inside_stroke(self):
        image = np.full((32, 32, 3), 130, "B")
        mask = np.zeros(image.shape[:2], bool)
        mask[5:27, 8:24] = True
        painted = image.copy()
        painted[mask] = [230, 30, 130]
        uniform, faded = fade(image, painted, mask, np.random.default_rng(42))
        for sample in uniform, faded:
            self.assertEqual(sample.dtype, image.dtype)
            np.testing.assert_array_equal(sample[~mask], image[~mask])
        np.testing.assert_allclose(uniform[mask].mean(0), faded[mask].mean(0), atol=0.5)
        np.testing.assert_array_equal(faded[5, 8], [140, 120, 130])
        np.testing.assert_array_equal(faded[16, 16], painted[16, 16])
        np.testing.assert_array_equal(uniform[5, 8], uniform[16, 16])

    def test_one_pixel_width_has_no_distinct_core(self):
        mask = np.eye(32, dtype=bool)
        image = np.zeros((32, 32, 3), "B")
        painted = image.copy()
        painted[mask] = 100
        for seed in range(10):
            a, b = fade(image, painted, mask, np.random.default_rng(seed))
            np.testing.assert_array_equal(a, b)
