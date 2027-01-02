import unittest

import numpy as np

from normal_parts.shared_mobile_alignment import (
    Alignment,
    centered,
    patterns,
    search,
    variants,
)


class AlignmentTests(unittest.TestCase):
    def test_column_brightness_invariance(self):
        patches = np.arange(24).reshape(2, 3, 4).astype(float)
        np.testing.assert_allclose(centered(patches), centered(patches + [4, 3, 1, 7]))
        self.assertFalse(centered(np.ones_like(patches)).any())

    def test_pattern_uses_learned_lengths(self):
        sizes = np.array([50, 80])
        medians = np.ones((2, 33, 97), "f")
        widths, x, y, templates = patterns(sizes, 12, medians)
        np.testing.assert_array_equal(widths, [32, 50, 80])
        self.assertEqual(templates.shape, (3, *x.shape))
        self.assertEqual(y.shape, x.shape)

    def test_recover_shift_from_texture(self):
        image = np.random.default_rng(42).integers(0, 256, (90, 130), dtype="B")
        y, x = np.mgrid[-7:8, 0:40]
        template = centered(image[40 + y, 30 + x].astype("f")[None])
        best, fixed = search(image, np.array([28, 39]), 0, x, y, template, 13)
        np.testing.assert_allclose(best[0, :3], [30, 40, 0])
        self.assertAlmostEqual(best[0, 3], 1, places=5)
        self.assertGreater(best[0, 3], fixed[0])

    def test_fixed_comparison_includes_unshifted_for_odd_radius_step(self):
        image = np.random.default_rng(7).integers(0, 256, (90, 130), dtype="B")
        y, x = np.mgrid[-7:8, 0:40]
        template = centered(image[40 + y, 30 + x].astype("f")[None])
        _, fixed = search(image, np.array([30, 40]), 0, x, y, template, 9)
        self.assertAlmostEqual(fixed[0], 1, places=5)

    def test_familiar_pair_produces_no_new_warning(self):
        model = Alignment(np.array([40, 57, 83]), None, None, None, 13)
        mask = model.mask(
            (160, 160), np.array([[15, 15], [15, 75]]), np.zeros(2), np.array([1, 2])
        )
        self.assertFalse(mask.any())

    def test_union_retains_disjoint_warning(self):
        prior = np.eye(10, dtype=bool)
        aligned = np.fliplr(prior)
        out = variants(prior, np.zeros_like(prior), aligned)
        self.assertTrue(np.array_equal(out["replace"], prior))
        self.assertEqual(out["union"].sum(), 20)
        self.assertTrue(np.array_equal(out["fixed"], prior))
        self.assertTrue(out["wider"][0, 1])
