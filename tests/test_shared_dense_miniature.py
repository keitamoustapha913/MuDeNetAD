import unittest

import numpy as np
import torch

from normal_parts import shared_dense_miniature as m


class MiniatureTests(unittest.TestCase):
    def setUp(self):
        y, x = np.ogrid[-20:21, -20:21]
        distance = np.hypot(y, x)
        self.pattern = np.where((distance >= 8) & (distance <= 16), 1, -1).astype("f")
        self.image = np.full((120, 150), 50, "B")
        self.image[20:61, 40:81] = np.where(self.pattern > 0, 200, 50)

    def test_find_pattern_after_translation(self):
        score, box = m.best(self.image, self.pattern)
        self.assertAlmostEqual(score, 1, places=5)
        self.assertEqual(box, (40, 20, 41))

    def test_multiscale_recovers_smaller_copy(self):
        pattern = m.resize(self.pattern, round(0.625 * 41))
        im = np.full_like(self.image, 50)
        box = (90, 55, len(pattern))
        im[m.crop(box)] = (125 + 60 * pattern).astype("B")
        score, found = m.small(im, self.pattern)
        self.assertEqual(found, box)
        self.assertGreater(score, 0.99)
        self.assertGreater(score, m.best(im, self.pattern)[0])

    def test_region_preserves_opening_and_ignores_isolated_noise(self):
        patch = self.image[20:61, 40:81].copy()
        patch[0, 0] = 250
        np.testing.assert_array_equal(m.pseudo(patch, self.pattern), self.pattern > 0)
        self.assertFalse(m.pseudo(np.zeros_like(patch), self.pattern).any())

    def test_synthetic_labels_stay_inside_inserted_crop(self):
        original = self.image.copy()
        im, mask, box = m.synthetic(
            self.image, self.pattern, 0.5, np.random.default_rng(42)
        )
        self.assertGreater(mask.sum(), 0)
        self.assertEqual(mask.sum(), mask[m.crop(box)].sum())
        im[m.crop(box)] = original[m.crop(box)]
        np.testing.assert_array_equal(im, original)
        np.testing.assert_array_equal(self.image, original)

    def test_fixed_seed_and_rng_isolation(self):
        state = torch.get_rng_state()
        nets = [m.train([self.image], self.pattern, 42, steps=2) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for a, b in zip(nets[0].parameters(), nets[1].parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_outlines_use_only_the_selected_window(self):
        net = m.train([self.image], self.pattern, 7, steps=2)
        box = (40, 20, 41)
        masks = dict(m.outline(self.image, self.pattern, box, net))
        self.assertEqual(set(masks), {"template", "contrast", "network"})
        for mask in masks.values():
            self.assertEqual(mask.shape, self.image.shape)
            self.assertEqual(mask.sum(), mask[m.crop(box)].sum())
        np.testing.assert_array_equal(masks["template"], masks["contrast"])
