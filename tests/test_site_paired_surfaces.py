import unittest

import numpy as np

from normal_parts import site_paired_surfaces as surface


class PairedSurfacesTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((160, 400, 3), "B")
        self.image[45:115, 25:95] = (50, 130, 230)
        self.image[45:115, 305:375] = (50, 130, 230)
        self.image[76:84, 95:305] = (220, 100, 80)

    def test_normal_and_novel_link_on_both_axes(self):
        other = self.image.copy()
        other[76:84, 95:305] = (240, 240, 240)
        normal = self.image[None]
        images = (normal, normal, np.stack([self.image, other]))
        masks = surface.review(images, 0)
        self.assertEqual(list(masks), [1])
        self.assertTrue(masks[1][80, 200])
        self.assertFalse(masks[1][80, 50])
        rotated = surface.review(tuple(x.swapaxes(1, 2) for x in images), 1)
        np.testing.assert_array_equal(masks[1], rotated[1].T)

    def test_extra_body_is_local(self):
        extra = self.image.copy()
        extra[23:93, 170:240] = (50, 130, 230)
        normal = self.image[None]
        out = surface.review((normal, normal, extra[None]), 0)[0]
        self.assertTrue(out[60, 200])
        self.assertFalse(out[60, 50] or out[60, 340])

    def test_declines_unstable_normal_pair(self):
        normal = self.image[None]
        empty = np.zeros_like(normal)
        self.assertEqual(surface.review((normal, empty, normal), 0), {})

    def test_fragment_requires_a_complete_link_and_a_shorter_segment(self):
        im = self.image.copy()
        im[55:63, 152:250] = im[80, 200]
        args = surface.link(self.image, surface.bodies(self.image))
        mask = surface.fragment(im, *args)
        self.assertTrue(mask[58, 190])
        self.assertFalse(mask[80, 190])
        im[55:63, 95:305] = im[80, 200]
        self.assertIsNone(surface.fragment(im, *args))

    def test_split_requires_color_on_both_sides(self):
        values = np.ones((96, 64), "f")
        values[44:52] = 0
        self.assertEqual(surface.split_width(values), 32)
        values[52:] = 0
        self.assertEqual(surface.split_width(values), 0)
