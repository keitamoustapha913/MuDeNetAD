import unittest

import numpy as np

from normal_parts.site_region_contrast import Contrast, features, relative


class ContrastTests(unittest.TestCase):
    def setUp(self):
        self.region = np.ones((80, 80), bool)
        self.core = np.zeros((20, 20), bool)
        self.core[3:17, 3:17] = True
        self.rule = Contrast(
            0, self.region, self.core, np.full(9, 0.5), np.full(9, 5.0)
        )
        self.field = np.full((20, 20, 9), 10.0)

    def test_constant_channel_and_relative_brightness(self):
        x = np.array([[0, 1], [0, 2]], float)
        np.testing.assert_allclose(relative(x), relative(4 * x))
        self.assertTrue(np.isfinite(relative(x)).all())
        self.assertEqual(features(np.zeros((79, 81, 3), "B")).shape, (20, 21, 9))

    def test_localize_connected_minimum_only(self):
        self.field[5:7, 5:7, 0] = 1
        self.field[10:16, 10:16, 0] = 3
        mask = self.rule.refine(self.field)
        self.assertEqual(mask.sum(), 64)
        self.assertTrue(mask[20:28, 20:28].all())

    def test_keep_broad_and_uniform_warnings(self):
        self.assertIs(self.rule.refine(self.field), self.region)
        self.field[:13, :, 1] = 1
        self.assertIs(self.rule.refine(self.field), self.region)

    def test_compensate_for_smoothed_texture(self):
        self.field[10, 10, 8] = 0
        self.assertGreater(self.rule.refine(self.field).sum(), 16)
