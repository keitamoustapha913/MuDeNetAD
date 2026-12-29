import unittest

import cv2 as cv
import numpy as np

from normal_parts import site_cell_surfaces as surface


class CellSurfacesTest(unittest.TestCase):
    def test_native_color_indices_match_network_channel_order(self):
        image = np.array(
            [[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]], dtype="B"
        )
        np.testing.assert_array_equal(surface.quantize(image, 32), [[448, 56, 7, 511]])
        self.assertEqual(surface.quantize(image, 8)[0, -1], 32767)

    def test_alignment_is_independent_of_quarter_turn(self):
        mask = np.zeros((120, 120), "B")
        mask[54:66, 40:80] = 1
        im = np.repeat((mask * 200)[:, :, None], 3, axis=2)
        im[58:62, 80:110] = 140
        a, b = next(surface.align(im, mask, 480, 60))
        c, d = next(surface.align(np.rot90(im), np.rot90(mask), 480, 60))
        np.testing.assert_array_equal(b, d)
        np.testing.assert_array_equal(a, c)
        self.assertGreater(a[:, 90:].sum(), a[:, :30].sum())

    def test_difference_separates_missing_and_surplus_pixels(self):
        im = np.zeros((80, 80, 3), "B")
        mask = np.zeros((80, 80), "B")
        mask[35:45, 30:50] = 1
        mask[48:54, 30:40] = 1
        labels, _, _ = surface.components(mask)
        body = np.zeros((41, 41), "f")
        body[15:25, 8:32] = 1
        body[8:15, 10:20] = 1
        model = (0, [(body, np.zeros_like(body))])
        missing = surface.match(im, mask, labels, [1], [40, 40], model, False)
        extra = surface.match(im, mask, labels, [1, 2], [40, 40], model, True)
        self.assertGreater(missing[:35].sum(), 30)
        self.assertTrue(extra[50, 35])
        self.assertFalse(extra[40, 35])

    def test_rare_colors_and_unoccupied_material_are_distinct(self):
        im = np.zeros((60, 60, 3), "B")
        im[10:20, 10:20] = [200, 30, 30]
        im[30:44, 30:44] = [90, 90, 90]
        occupied = np.zeros((60, 60), "B")
        occupied[10:20, 10:20] = 1
        allowed = np.ones((60, 60), bool)
        distance = np.zeros(32768)
        distance[surface.quantize(im, 8)[10, 10]] = 5
        stain, extra = surface.evidence(
            im, occupied, np.zeros_like(im), allowed, allowed, distance
        )
        self.assertEqual(stain[0], 100)
        self.assertEqual(extra[0], 196)

    def test_rectangularity_uses_rotated_extent(self):
        mask = np.zeros((100, 100), "B")
        cv.fillConvexPoly(mask, cv.boxPoints(((50, 50), (20, 50), 45)).astype("i"), 1)
        self.assertGreater(surface.fill(mask), 0.85)
        self.assertEqual(surface.fill(mask * 0), 0)

    def test_refine_rejects_divider_color_and_keeps_similar_interior_shades(self):
        image = np.zeros((100, 100, 3), "B")
        image[:] = [140, 170, 170]
        image[20:40, 20:80] = [45, 165, 240]
        image[40:60, 20:80] = [45, 100, 165]
        image[60:80, 20:80] = [34, 12, 16]
        inside = np.zeros(image.shape[:2], bool)
        inside[20:80, 20:80] = True
        table = np.zeros(512)
        codes = surface.quantize(image, 32)
        table[codes[0, 0]] = 1
        table[codes[30, 30]] = 1
        result = surface.refine(image[None], inside, table)
        self.assertFalse(result[codes[0, 0]])
        self.assertTrue(result[codes[30, 30]])
        self.assertTrue(result[codes[50, 30]])
        self.assertFalse(result[codes[70, 30]])
