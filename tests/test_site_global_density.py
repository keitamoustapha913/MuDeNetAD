import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from normal_parts import site_global_density as gd
from normal_parts import site_item_density as items


class GlobalDensityTests(unittest.TestCase):
    def test_grid_is_full_frame_with_same_patch_statistics(self):
        image = np.random.default_rng(42).integers(
            256, size=(151, 151, 3), dtype=np.uint8
        )
        grid = gd.grid(image)
        self.assertEqual(grid.shape, (38, 38, 18))
        np.testing.assert_array_equal(grid[3, 3], items.descriptors(image)[14, 14])
        np.testing.assert_array_equal(
            items.features(image), items.descriptors(image)[12:139:5, 12:139:5]
        )

    def test_calibration_excludes_each_scored_photo(self):
        raw = np.random.default_rng(7).normal(size=(5, 25, 30)).astype("f")
        reference, limits = gd.calibrate(raw)
        fields = [cv.blur(x, (3, 3)) for x in raw]
        expected = []
        for i, x in enumerate(fields):
            others = np.stack(fields[:i] + fields[i + 1 :]).astype(float)
            mu = cv.blur(others.mean(0), (9, 9))
            spread = np.sqrt(
                np.maximum(cv.blur((others**2).mean(0), (9, 9)) - mu * mu, 0)
            )
            expected.append(((x - mu) / (spread + max(0.05, np.median(spread)))).max())
        self.assertAlmostEqual(limits[1], max(expected), places=5)
        self.assertAlmostEqual(limits[0], np.max(fields))
        np.testing.assert_allclose(
            reference[..., 0], cv.blur(np.mean(fields, 0), (9, 9)), atol=1e-6
        )

    def test_repeated_peak_is_less_surprising_than_a_new_one(self):
        raw = np.zeros((4, 42, 42), "f")
        raw[:, :, 5:15] = 10
        reference, limits = gd.calibrate(raw)
        test = raw[0].copy()
        test[:, 25:35] = 10
        baseline, local = gd.responses(test, reference)
        self.assertFalse((baseline > limits[0]).any())
        self.assertTrue(np.isfinite(local).all())
        self.assertGreater(local[15, 30], limits[1])
        self.assertLessEqual(local[15, 10], limits[1])

    def test_strict_cutoff_and_projection(self):
        x = np.array([[0, 2], [3, 1]])
        mask = gd.mask(x, 2, (8, 8))
        self.assertEqual(mask.sum(), 16)
        self.assertTrue(mask[4:, :4].all())

    def test_healthy_alarm_counts_toward_pooled_overlap(self):
        healthy = (True, False, 4, 0, 0)
        damage = (False, False, 4, 4, 4)
        empty = (True, False, 0, 0, 0)
        result = gd.report([(healthy, empty), (damage, damage)])
        self.assertEqual(result["global"]["healthy_alarms"], 1)
        self.assertEqual(result["global"]["pooled"], 66.667)
        self.assertEqual(result["spatial"]["pooled"], 100)

    def test_reject_insufficient_references_and_repeated_roots(self):
        with self.assertRaises(ValueError):
            gd.calibrate([np.zeros((2, 2))])
        with self.assertRaises(ValueError):
            gd.benchmark([Path(".")] * 5, [42])
