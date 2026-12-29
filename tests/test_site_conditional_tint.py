import unittest
from dataclasses import replace

import numpy as np

from normal_parts import site_conditional_tint as tint


class ConditionalTintTest(unittest.TestCase):
    def setUp(self):
        self.model = tint.Model(
            np.array([0, 1, 0], "f"),
            np.full(3, 80, "f"),
            160,
            np.zeros(256, "f"),
            np.ones(256, "f"),
            7.0,
            True,
        )
        self.im = np.full((96, 96, 3), 80, "B")
        self.im[30:57, 30:57, 1] = 110

    def test_sign_and_isolated_weak_response(self):
        self.im[65:84, 65:84, 1] = 86
        m = tint.propose(self.model, self.im, 0)
        self.assertTrue(m[43, 43])
        self.assertFalse(m[75, 75])
        other = replace(
            self.model, direction=-self.model.direction, mean=-self.model.mean
        )
        np.testing.assert_array_equal(m, tint.propose(other, self.im, 0))

    def test_both_polarities(self):
        self.im[30:57, 30:57, 1] = 50
        self.assertTrue(tint.propose(self.model, self.im, 0)[43, 43])

    def test_protect_inventory_and_ignore_highlights(self):
        self.assertIsNone(tint.propose(self.model, self.im, 1000))
        self.im[30:57, 30:57] = 255
        self.assertIsNone(tint.propose(self.model, self.im, 0))

    def test_interpolate_missing_levels(self):
        pixels = np.array([[10, 10, 10], [30, 30, 30]], "B")
        mean, scale = tint.moments(pixels, np.zeros(3, "f"), self.model.direction)
        self.assertEqual(mean[20], 20)
        self.assertTrue(np.all(np.isfinite(scale) & (scale >= 1)))
        self.assertEqual(mean[255], 30)

    def test_decline_flat_training_and_empty_validation(self):
        blank = np.zeros_like(self.im)
        self.assertIsNone(tint.fit([blank], [blank]))
        self.assertIsNone(tint.fit([self.im], []))

    def test_calibration_suppresses_validation_response(self):
        rng = np.random.default_rng(42)
        ims = rng.integers(30, 170, (4, 96, 96, 3), dtype=np.uint8)
        model = tint.fit(ims[:3], ims[3:])
        self.assertIsNotNone(model)
        self.assertIsNone(tint.propose(model, ims[3], 0))

    def test_existing_warning_on_colorful_product_keeps_full_extent(self):
        colorful = replace(self.model, quiet=False)
        self.assertIsNone(tint.propose(colorful, self.im, 50))
        self.assertIsNotNone(tint.propose(colorful, self.im, 0))
