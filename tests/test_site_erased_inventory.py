import unittest

import numpy as np
import torch

from normal_parts import site_erased_inventory as inventory


class ErasedInventoryTest(unittest.TestCase):
    def setUp(self):
        labels = np.zeros((64, 96), np.uint8)
        labels[12:22, 12:53] = 1
        labels[36:46, 15:87] = 2
        self.data = (np.arange(3), np.stack([labels] * 3))
        self.images = [np.uint8(labels > 0) * 180 for _ in range(3)]

    def test_removal_alternates_and_keeps_source(self):
        before = np.stack(self.images)
        result = inventory.erased(self.images, self.data)
        self.assertEqual(result[0][16, 20], 0)
        self.assertEqual(result[0][40, 42], 180)
        self.assertEqual(result[1][16, 20], 180)
        self.assertEqual(result[1][40, 42], 0)
        np.testing.assert_array_equal(before, np.stack(self.images))

    def test_shortening_leaves_both_parts(self):
        a = inventory.shorten(self.images, self.data)
        b = inventory.shorten(self.images, self.data)
        np.testing.assert_array_equal(a, b)
        for im in a:
            self.assertLess(im.sum(), self.images[0].sum())
            for i in [1, 2]:
                self.assertTrue(im[self.data[1][0] == i].any())

    def test_statistics_and_decisions(self):
        field = np.zeros((2, 16, 24), "f")
        self.assertTrue(np.isfinite(inventory.stats(field)).all())
        field[:, 4:8, 5:14] = 0.4
        stats = inventory.stats(field)
        self.assertEqual(stats[1], 36)
        rng = np.random.default_rng(42)
        normal = rng.normal(size=(20, 13)).astype("f")
        missing = normal + 5
        state = torch.get_rng_state()
        flags = inventory.decisions((normal, missing, normal, normal.copy()), normal, 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(flags.any())

    def test_boundary_changes_only_broad_predictions(self):
        region = np.zeros((128, 192), bool)
        region[24:110, 36:156] = True
        image = np.zeros((64, 96), np.uint8)
        image[8:58, 12:85] = 130
        empty = np.zeros_like(region)
        local = empty.copy()
        local[30:32, 40:44] = True
        results = inventory.variants(empty, region, local, local, [False, True], image)
        self.assertGreater(results[-1].sum(), region.sum())
        np.testing.assert_array_equal(results[1], local)
        np.testing.assert_array_equal(results[2], region)
        np.testing.assert_array_equal(results[3], local)
        for result in inventory.variants(
            local, region, empty, region, [True, True], image
        ):
            np.testing.assert_array_equal(result, local)
        np.testing.assert_array_equal(inventory.borders(image * 0, region), region)
