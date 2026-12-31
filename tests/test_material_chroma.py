import unittest

import numpy as np

from normal_parts import material_chroma as chroma


class MaterialChromaTests(unittest.TestCase):
    def test_signed_differences_ignore_uniform_brightness(self):
        image = np.array([[[0, 120, 240]]], "B")
        a = chroma.differences(image)
        self.assertEqual([x.item() for x in a], [-120, -120, 240])
        for x, y in zip(a, chroma.differences(image + 10), strict=True):
            np.testing.assert_array_equal(x, y)

    def test_duplicate_levels_have_one_vote_per_direction(self):
        hist = np.zeros(511, int)
        hist[245] = 20
        self.assertEqual(chroma.tails(hist), [(-10, False), (-10, True)])
        self.assertFalse(chroma.tails(hist * 0))

    def test_counts_only_in_material_and_no_reflection_padding(self):
        image = np.zeros((20, 20, 3), "B")
        region = np.ones(image.shape[:2], bool)
        region[0, 0] = False
        image[:5, :5, 0] = 80
        hit, (count, peak) = next(chroma.fields(image, region, [[(60, True)], [], []]))
        self.assertEqual((count, peak), (24, 24))
        self.assertFalse(hit[0, 0])

    def test_distinguish_dense_and_scattered_excess(self):
        rng = np.random.default_rng(42)
        normal = rng.integers(80, 100, (10, 96, 96, 3), dtype="B")
        left = np.indices((96, 96))[1] < 48
        fit = chroma.fit(normal[:5], normal[5:], areas=[left, ~left])
        blank = np.zeros_like(left)
        for im in normal:
            self.assertFalse(fit(im, blank).any())
        changed = normal[0].copy()
        changed[25:47, 15:35, 0] = 240
        result = fit(changed, blank)
        self.assertTrue(result[34, 23])
        self.assertFalse(result[~left].any())
        self.assertFalse(blank.any())
        self.assertIs(fit(changed, left), left)

    def test_no_regions(self):
        images = np.zeros((5, 8, 8, 3), "B")
        self.assertIsNone(chroma.fit(images, images, areas=[]))
