import unittest

import numpy as np

from normal_parts import reciprocal_origin as origin


class OriginTest(unittest.TestCase):
    def test_translation_reversible_without_clipping(self):
        a = np.zeros((3, 2, 11, 15), bool)
        a[:, :, 4:7, 5:9] = True
        points = np.array([[[5, 4], [8, 7]]] * 3)
        shifted = origin.translate(a, points)
        self.assertTrue(shifted[0, 0, 5, 7])
        np.testing.assert_array_equal(origin.translate(shifted, points, True), a)

    def test_tip_needs_visible_connection(self):
        a = np.zeros((32, 120, 3), np.uint8)
        direction = np.array([1.0, -0.5, -0.5])
        self.assertIsNone(origin.tip(a, direction, 4))
        a[15:19, 18:80, 0] = 200
        a[4:8, 5:10, 1] = 200
        np.testing.assert_allclose(origin.tip(a, direction, 4), [18, 16.5])

    def test_horizontal_reference_mirrors_with_image(self):
        a = np.zeros((1, 6, 20, 3), np.uint8)
        a[:, :, :4, 2] = 255
        masks = np.ones((1, 2, 6, 10), bool)
        loc = origin.horizontal(a, masks)
        np.testing.assert_allclose(loc, [[6.5, 4.5]])
        np.testing.assert_allclose(
            origin.horizontal(a[:, :, ::-1], masks), loc[:, ::-1]
        )

    def test_only_one_empty_side_with_alert_and_attachment(self):
        grid = np.zeros((14, 8, 30, 3), np.uint8)
        masks = np.ones((14, 2, 8, 15), bool)
        masks[8:, 0] = False
        masks[9, 1] = False
        masks[10, 0, 2, 2] = True
        photos = np.zeros((6, 32, 120, 3), np.uint8)
        photos[:, 14:18, 16:90, 0] = 200
        photos[5] = 0
        frames = np.ones((14, 2, 6))
        frames[8:, 0, 1] = np.nan
        frames[11, 1, 1] = np.nan
        colors = np.tile([1.0, -0.5, -0.5], (14, 1))
        alerts = np.array([True, True, True, True, False, True])
        _, visible, anchors, ids, missing = origin.aligned(
            grid, masks, frames, colors, 4, photos, 0, 8, 8, alerts
        )
        np.testing.assert_array_equal(ids, [0])
        np.testing.assert_array_equal(missing, [[True, False]])
        self.assertFalse(visible[0, 0].any())
        np.testing.assert_allclose(anchors[0, 0], [3.625, 3.5])
