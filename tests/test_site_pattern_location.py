import unittest

import numpy as np

from normal_parts import site_pattern_location as location


class LocationTest(unittest.TestCase):
    def test_cells_allocate_whole_squared_error(self):
        rng = np.random.default_rng(4)
        bank = rng.normal(size=(8, 16, 16, 4))
        x = rng.normal(size=(3, 16, 16, 4))
        values = location.contributions(bank, x)
        totals = bank.sum((1, 2))
        expected = ((x.sum((1, 2)) - totals.mean(0)) / totals.std(0)) ** 2
        np.testing.assert_allclose(values.sum(1), expected.sum(1))
        self.assertTrue((values < 0).any())

    def test_exchange_matches_all_nonzero_shifts_and_keeps_empty_images_empty(self):
        rng = np.random.default_rng(11)
        masks = rng.random((8, 256)) > 0.9
        masks[3] = False
        area = np.tile(np.arange(256) + 10, (8, 1))
        hit = rng.integers(10, size=area.shape)
        result = location.controls(masks, area, hit)
        active = masks.any(1)
        overlaps = [
            (np.roll(masks[active], k, axis=0) * hit[active]).sum()
            for k in range(1, active.sum())
        ]
        self.assertAlmostEqual(result[3], np.mean(overlaps))
        self.assertEqual(result[4], (masks[:, ::-1] * area).sum() + hit.sum())
        self.assertEqual(result[-1], 7)

    def test_single_alarm_and_different_image_sizes(self):
        area = np.ones((2, 256))
        mask = np.zeros_like(area, bool)
        mask[0, 0] = True
        row = location.controls(mask, area, mask.astype(int))
        self.assertEqual(row[3], 1)
        area[0, 0] = 2
        with self.assertRaises(ValueError):
            location.controls(mask, area, mask.astype(int))
