import unittest

import numpy as np
import torch

from normal_parts import site_chroma_profile as profile
from normal_parts import site_registered_identity as registered


class TestProfile(unittest.TestCase):
    def test_extent_preserves_unoccupied_rows_and_pixels(self):
        images = np.zeros((14, 20, 12, 3), np.uint8)
        images[:12, ..., 1] = 100
        images[12, :5, :, 1] = 100
        support = np.zeros((20, 12), bool)
        support[2:18, 3:9] = True
        support[9] = False
        masks = profile.compare(images, support, 10, 2, 42)
        self.assertEqual(masks.shape, (2, 5, 20, 12))
        self.assertFalse(masks[:, :, ~support].any())
        self.assertGreater(masks[-1, -1].sum(), support.sum() * 0.8)

    def test_supported_needs_repeated_deficits(self):
        x = np.ones((14, 20), dtype="f") * 15
        x[12, :2] = 0
        x[13, :6] = 0
        p = profile.predict(x, 10, 2, 7)
        self.assertFalse(p[0, -1].any())
        self.assertTrue(p[1, 0].all())
        self.assertTrue(p[1, 1, :10].all())
        self.assertFalse(p[1, 1, 10:].any())

    def test_reproducibility(self):
        x = np.ones((10, 20), dtype="f") * 10
        state = torch.get_rng_state()
        a = profile.learn_extent(x, 7, 10)(x)
        b = profile.learn_extent(x, 7, 10)(x)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_ineligible_layout_has_no_updates(self):
        images = np.zeros((3, 16, 16, 3), np.uint8)
        masks = registered.compare(
            images, images, images, np.zeros((3, 1, 5)), None, 42, extent=True
        )
        self.assertEqual(masks.shape, (3, 11, 16, 16))
        self.assertFalse(masks.any())
