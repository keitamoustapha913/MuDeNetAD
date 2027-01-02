import unittest

import numpy as np

from normal_parts.shared_mobile_visibility import (
    calibrate,
    detail,
    missing,
    scale,
    variants,
)


class VisibilityTests(unittest.TestCase):
    def test_scale_is_local_and_handles_blank_patches(self):
        base = np.arange(25).reshape(5, 5)
        values = scale(np.stack([base, base * 4, base * 0]), 0.95, 220)
        np.testing.assert_allclose(values[0], values[1])
        self.assertFalse(values[2].any())

    def test_contrast_ignores_uniform_lighting_change(self):
        a = np.arange(25).reshape(1, 1, 5, 5)
        np.testing.assert_allclose(detail(a), detail(3 * a + 5))
        self.assertFalse(detail(np.ones_like(a)).any())

    def test_background_match_cannot_trigger_texture_loss(self):
        patches = np.zeros((4, 2, 7, 7), "B")
        patches[:2, :, ::2] = 220
        points = np.zeros((4, 2, 3))
        points[:, :, 2] = [0.8, 0.4]
        points[-1, 0, 2] = 0.39
        gaps = missing(patches, points, 2, 1)
        self.assertFalse(gaps[:2].any())
        self.assertTrue(gaps[2].all())
        self.assertFalse(gaps[3].any())

    def test_larger_test_area_does_not_shift_limit(self):
        masks = (
            np.arange(9).reshape(1, 1, 3, 3)
            < np.array([2, 4, 4, 5, 9])[:, None, None, None]
        )
        self.assertEqual(
            calibrate(masks, 2).ravel().tolist(), [False, False, False, True, True]
        )

    def test_retain_overlapping_local_predictions_only(self):
        old = np.eye(5, dtype=bool)
        new = np.fliplr(old)
        empty = np.zeros_like(old)
        options = variants(old, empty, new, new)
        self.assertIs(options["brightness"], old)
        self.assertEqual(options["retain"].sum(), 9)
        self.assertIs(variants(~empty, empty, new, new)["retain"], new)
        self.assertIs(variants(old, empty, empty, empty)["retain"], old)
