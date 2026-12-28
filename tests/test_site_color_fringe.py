import unittest

import numpy as np

from normal_parts.site_extra_shape import color_fringe


class ColorFringeTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((30, 50, 3), np.uint8)
        self.core = np.zeros((30, 50), bool)
        self.core[5:25, 5:25] = True
        self.image[self.core] = (20, 160, 240)
        self.outline = np.zeros_like(self.core)
        self.outline[4:26, 4:26] = True
        self.matched = np.zeros_like(self.core)

    def evaluate(self):
        return color_fringe(self.image, self.core, self.matched, self.outline)

    def test_follow_faint_continuation_until_matched_part(self):
        self.image[5:25, 25:43] = (65, 135, 175)
        self.matched[:, 34] = True
        result = self.evaluate()
        self.assertTrue(result[12, 33])
        self.assertFalse(result[12, 34:].any())
        self.assertTrue(result[self.outline].all())

    def test_exclude_disconnected_saturated_region_and_gray_background(self):
        self.image[5:25, 25:29] = 210
        self.image[5:25, 29:40] = (20, 160, 240)
        self.assertIs(self.evaluate(), self.outline)

    def test_reject_edge_noise_and_excessive_growth(self):
        for stop in (28, 50):
            self.image[5:25, 25:stop] = (65, 135, 175)
            self.assertIs(self.evaluate(), self.outline)

    def test_neutral_core_does_not_expand(self):
        self.image[self.core] = 120
        self.image[5:25, 25:40] = (20, 160, 240)
        self.assertIs(self.evaluate(), self.outline)
