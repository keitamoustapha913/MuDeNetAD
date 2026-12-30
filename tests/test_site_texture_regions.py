import unittest

import numpy as np

from normal_parts import site_texture_regions as texture


class TextureRegionTests(unittest.TestCase):
    def test_constant_background_declines(self):
        images = np.zeros((4, 128, 128, 3), np.uint8)
        self.assertIsNone(texture.discover(images))
        masks = texture.compare(images, images, images, 7)
        self.assertEqual(masks.shape, (4, 2, 128, 128))
        self.assertFalse(masks.any())

    def test_unsplit_control_finds_two_regions_without_coordinates(self):
        train = np.zeros((5, 128, 128, 3), np.uint8)
        train[:, 10:110, 10:40, 2] = 255
        train[:, 10:110, 80:110, 1] = 255
        cells = texture.discover(train, subdivide=False)
        self.assertEqual(cells.shape, (2, 64, 64))
        self.assertFalse((cells[0] & cells[1]).any())
        self.assertTrue(cells.any(0)[20, 45])

    def test_learned_thresholds_and_margin_are_region_specific(self):
        left = np.indices((64, 64))[1] < 32
        regions = np.stack([left, ~left])
        healthy = np.zeros((2, 64, 64, 3), np.float32)
        healthy[:, left, 0] = 0.8
        healthy[:, ~left, 1] = 0.9
        queries = healthy.copy()
        queries[0, left, 0] = 0.75
        queries[1, ~left, 1] = 0.5
        masks = texture.predict(regions, healthy, queries)
        np.testing.assert_array_equal(masks[0, 0], left.repeat(2, 0).repeat(2, 1))
        self.assertFalse(masks[0, 1].any())
        self.assertTrue(masks[1, :, :, 64:].all())
        self.assertFalse(masks[1, :, :, :64].any())
        healthy[1, left, 0] = 0.5
        self.assertFalse(texture.predict(regions, healthy, queries).any())
