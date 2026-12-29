import unittest

import numpy as np

from normal_parts.site_color_choice import WIDTHS, ColorChoice, features, fit


class ColorChoiceTests(unittest.TestCase):
    def setUp(self):
        stats = np.tile([0, 0, 1, 1, 0], (256, 1))
        self.model = ColorChoice(stats, np.full(len(WIDTHS), 10))
        self.image = np.full((48, 48, 3), 100, "B")
        self.first = np.zeros((48, 48), bool)
        self.first[2:14, 2:14] = True
        self.second = np.rot90(self.first, 2)
        self.mask = self.first | self.second

    def test_selects_only_discolored_region_in_either_order(self):
        for target in [self.first, self.second]:
            im = self.image.copy()
            im[target, 1] = 120
            np.testing.assert_array_equal(self.model.predict(im, self.mask), target)

    def test_keeps_ambiguous_pairs(self):
        self.image[self.first] = 255
        self.assertIs(self.model.predict(self.image, self.mask), self.mask)
        self.image[self.mask, 1] = 120
        self.assertIs(self.model.predict(self.image, self.mask), self.mask)

    def test_skips_single_and_uncalibrated_regions(self):
        self.image[self.first, 1] = 120
        self.assertIs(self.model.predict(self.image, self.first), self.first)
        prior = self.first.copy()
        prior[-1, -1] = True
        self.assertIs(self.model.predict(self.image, prior), prior)

    def test_reproducible_conditional_fit(self):
        x = features(self.image).reshape(-1, 3)
        table = fit(x, 7, steps=3)
        np.testing.assert_array_equal(table, fit(x, 7, steps=3))
        self.assertEqual(table.shape, (256, 5))
        self.assertTrue(np.all(table[:, 2:4] >= 1))
