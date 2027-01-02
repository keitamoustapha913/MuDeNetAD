import unittest

import numpy as np

from normal_parts.shared_site_growth import (
    border_fraction,
    combine,
    connected,
    expand,
    learn_border,
)


class GrowthTest(unittest.TestCase):
    def test_only_seeded_components_survive(self):
        support = np.zeros((20, 20), bool)
        support[1:4, 1:4] = True
        support[13:17, 14:18] = True
        seed = np.zeros_like(support)
        seed[2, 2] = seed[10, 10] = True
        result = connected(support, seed)
        self.assertEqual(result.sum(), 9)
        self.assertFalse(result[10, 10])

    def test_local_growth_rejects_large_background_changes(self):
        image = np.zeros((32, 32, 3), "B")
        seed = np.zeros((32, 32), bool)
        seed[12, 12] = True
        stats = 50, np.zeros_like(seed, float)
        changed = image.copy()
        changed[10:16, 9:16] = 100
        grown = expand(changed, image, seed, 90, stats)
        self.assertEqual(grown.sum(), 42)
        np.testing.assert_array_equal(expand(image + 100, image, seed, 90, stats), seed)
        self.assertFalse(expand(changed, image, seed & False, 90, stats).any())

    def test_healthy_border_fit_separates_partial_seed(self):
        im = np.zeros((48, 64, 3), "B")
        im[8:24, 8:24, 1] = 255
        im[8:24, 40:56, 1] = 255
        radius, limit = learn_border([im], 90, 256)
        core = im[:, :, 1] > 0
        body = core.copy()
        body[:, 32:] = False
        self.assertLessEqual(border_fraction(core, body, radius), limit)
        body[:, 16:] = False
        self.assertGreater(border_fraction(core, body, radius), limit)

    def test_size_control_protects_large_prior(self):
        prior = np.ones((30, 30), bool)
        seed = np.zeros_like(prior)
        seed[:15] = True
        np.testing.assert_array_equal(combine(prior, seed, seed, 100), prior)
        np.testing.assert_array_equal(combine(~prior, seed, seed, 100), seed)

    def test_direct_growth_does_not_jump_across_a_gap(self):
        image = np.zeros((48, 48, 3), "B")
        bg = image.copy()
        image[10:30, 10:20] = 100
        image[10:30, 22:32] = 100
        seed = np.zeros((48, 48), bool)
        seed[15, 15] = True
        stats = 640, np.zeros_like(seed, float)
        direct = expand(image, bg, seed, 90, stats, bridge=False)
        joined = expand(image, bg, seed, 90, stats)
        self.assertFalse(direct[15, 25])
        self.assertTrue(joined[15, 25])
