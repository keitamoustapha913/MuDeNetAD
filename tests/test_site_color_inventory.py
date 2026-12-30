import unittest

import numpy as np

from normal_parts import site_color_inventory as colors
from normal_parts import site_local_mix as mix


class TestColorInventory(unittest.TestCase):
    def test_preserve_texture_and_compare_priorities(self):
        regions = np.array([[[1, 0], [0, 0]], [[0, 0], [0, 1]]], bool)
        flags = np.array([[[1, 0], [0, 1]]] * 3, bool)
        material = np.zeros((3, 4, 4), bool)
        material[0, 0, 0] = True
        items = np.zeros_like(material)
        items[:2, 0, 3] = True
        masks = colors.proposals(flags, regions, material, items)
        self.assertEqual(masks.shape, (3, 5, 4, 4))
        self.assertFalse(masks[0].any())
        self.assertTrue(masks[1, 0, :2, :2].all())
        self.assertTrue(masks[1, 1, 2:, 2:].all())
        np.testing.assert_array_equal(masks[1, 3], items[1])
        np.testing.assert_array_equal(masks[2, 3], masks[2, 1])

    def test_surplus_needs_both_strength_and_imbalance(self):
        points = np.zeros((5, 4, 3))
        points[:2, -2, 2] = 2
        points[2:, -1, 2] = [1, 3, 3]
        errors = np.array([0.1, 0.2, 0.3, 0.1, 0.3])
        np.testing.assert_array_equal(
            mix.surplus(points, errors, 2), [False, False, True]
        )

    def test_shortage_from_normal_samples(self):
        hues = np.tile(np.array([[5, 5, 50, 50]], dtype=np.uint8), (12, 4, 1))
        hues[-1] = 5
        flags = colors.missing(hues, np.ones((2, 2), bool), 8, 2, 42)
        self.assertFalse(flags[0].any())
        self.assertTrue(flags[1].all())

    def test_no_regions_no_intervention(self):
        train = np.zeros((12, 128, 128, 3), np.uint8)
        out = colors.compare(None, train, train, train, None, None, 7)
        self.assertEqual(out.shape, (12, 5, 128, 128))
        self.assertFalse(out.any())
