import unittest

import numpy as np

from normal_parts import site_color_support as support


class ColorSupportTests(unittest.TestCase):
    def setUp(self):
        self.color = np.zeros((24, 24), bool)
        self.color[8:16, 8:16] = True
        self.fine = np.zeros_like(self.color)
        self.fine[10:14, 10:14] = True
        self.patches = {"coincident": self.color, "fine_only": self.fine}
        self.active = np.zeros((12, 12), bool)

    def test_smooth_mark_prefers_fine_outline(self):
        choices = support.outlines(self.patches, self.active, 64)
        np.testing.assert_array_equal(choices["enclosed"], self.fine)
        np.testing.assert_array_equal(choices["color_only"], self.color)

    def test_unrelated_peak_cannot_replace_mark(self):
        self.fine[:] = False
        self.fine[:4, :4] = True
        self.assertEqual(
            list(support.outlines(self.patches, self.active, 64)), ["color_only"]
        )

    def test_expansion_requires_single_majority(self):
        self.active[4:8, 4] = True
        self.active[4:8, 7] = True
        self.assertNotIn("supported", support.outlines(self.patches, self.active, 64))

    def test_touching_chain_abstains(self):
        self.active[:] = True
        self.assertNotIn("enclosed", support.outlines(self.patches, self.active, 64))

    def test_recovers_remainder_and_compares_convex_completion(self):
        self.active[4:8, 4:10] = True
        self.active[4, 8] = False
        choices = support.outlines(self.patches, self.active, 64)
        self.assertEqual(choices["supported"].sum(), 92)
        self.assertEqual(choices["enclosed"].sum(), 96)
        self.assertNotIn("surface", choices)

    def test_empty_mark_and_unqualified_product(self):
        self.color[:] = False
        self.assertEqual(support.outlines(self.patches, self.active, 64), {})
        result = support.extend(None, {42: {"contour_partner": [1]}}, {}, {}, None)
        self.assertEqual(result[42], {key: [1] for key in support.METHODS})

    def test_partial_contact_does_not_absorb_larger_neighbor(self):
        self.active[4:8, 5:11] = True
        self.assertNotIn("supported", support.outlines(self.patches, self.active, 64))
