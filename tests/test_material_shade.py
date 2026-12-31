import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import material_shade as shade


class MaterialShadeTests(unittest.TestCase):
    def test_require_neighboring_levels_in_same_component(self):
        allowed = np.ones((12, 20), bool)
        a = np.zeros_like(allowed)
        a[3, 3] = True
        b = np.zeros_like(allowed)
        b[2:6, 2:6] = True
        b[2:6, 12:16] = True
        self.assertFalse(shade.outline([a, ~allowed, b], allowed).any())
        got = shade.outline([a, b], allowed)
        self.assertEqual(got.sum(), 16)
        self.assertTrue(got[5, 5])
        self.assertFalse(got[3, 13])
        self.assertEqual(shade.outline([a, b], allowed, single=True).sum(), 32)

    def test_enclosed_holes_stay_within_material(self):
        allowed = np.ones((10, 10), bool)
        allowed[5, 5] = False
        ring = np.zeros_like(allowed)
        ring[1:-1, 1:-1] = True
        ring[3:-3, 3:-3] = False
        result = shade.outline([ring, ring], allowed)
        self.assertTrue(result[4, 4])
        self.assertFalse(result[5, 5])

    def test_uniform_material_cannot_confirm_multiple_levels(self):
        image = np.full((30, 30, 3), 100, "B")
        self.assertIsNone(shade.learn([image], [image], np.ones((30, 30), bool)))

    def test_healthy_limits_and_prior_preservation(self):
        rng = np.random.default_rng(42)
        images = rng.integers(10, 230, size=(10, 64, 64, 1), dtype="B").repeat(3, 3)
        left = np.indices((64, 64))[1] < 32
        with patch.object(shade.change_regions, "stable", return_value=[left, ~left]):
            model = shade.fit(images[:5], images[5:])
        blank = np.zeros_like(left)
        for im in images:
            self.assertFalse(model(im, blank).any())
        im = images[0].copy()
        im[10:30, 4:24] = 0
        self.assertTrue(model(im, blank)[10:30, 4:24].all())
        self.assertIs(model(im, left), left)
        self.assertFalse(blank.any())

    def test_share_discovered_regions_without_refitting(self):
        from normal_parts import material_origin

        images = np.zeros((5, 32, 32, 3), "B")
        with patch.object(shade.change_regions, "stable", side_effect=AssertionError):
            for fit in (shade.fit, material_origin.fit_images):
                self.assertIsNone(fit(images, images, areas=[]))
