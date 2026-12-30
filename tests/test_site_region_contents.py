import unittest

import numpy as np

from normal_parts import site_region_contents as contents


class RegionContentsTests(unittest.TestCase):
    def test_partition_uses_all_pixels_with_nonconsecutive_ids(self):
        images = np.zeros((1, 128, 128, 3), dtype="B")
        images[:, 0, 0] = [255, 128, 64]
        labels = np.tile([3, 5], 512)
        codes, cells = contents.encode(images, labels)
        self.assertEqual(codes[0, 0, 0], 7 * 64 + 4 * 8 + 2)
        np.testing.assert_array_equal(cells.sum(0), np.ones((128, 128)))
        self.assertTrue(cells[0, :, :4].all())
        self.assertTrue(cells[1, :, 4:8].all())

    def test_shortage_marks_region_and_excess_marks_only_contents(self):
        cells = np.array([[[1, 1, 1, 0, 0, 0]], [[0, 0, 0, 1, 1, 1]]], bool)
        codes = np.array([[[1, 0, 0, 1, 0, 0]]] * 3 + [[[0, 0, 0, 1, 1, 0]]])
        table = np.array([0.0, 1.0])
        pred = contents.contents(codes, cells, table, 2, 1)
        np.testing.assert_array_equal(pred, [[[1, 1, 1, 1, 1, 0]]])
        codes[2] = codes[3]
        self.assertFalse(contents.contents(codes, cells, table, 2, 1).any())

    def test_primary_and_fallback_order_is_independent_of_correctness(self):
        previous = np.array([[4, 8, 0], [0, 9, 0], [3, 5, 1]])
        candidate = np.array([[[1, 8, 1]], [[2, 9, 1]], [[0, 5, 0]]])
        merged = contents.combine(previous, candidate)
        np.testing.assert_array_equal(merged[:, 0], previous)
        np.testing.assert_array_equal(merged[:, 1], [[4, 8, 0], [2, 9, 1], [3, 5, 1]])
        np.testing.assert_array_equal(merged[:, 2], [[1, 8, 1], [2, 9, 1], [3, 5, 1]])
