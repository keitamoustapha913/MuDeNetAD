from unittest import TestCase

import cv2 as cv
import numpy as np

from normal_parts.rim_results import policies
from normal_parts.rim_scan import RimScan, rim_sample


class RimTests(TestCase):
    def test_synthetic_damage_tracks_changed_pixels(self):
        image = np.full((120, 120, 3), 30, np.uint8)
        cv.circle(image, (60, 60), 13, (220, 220, 220), 5)
        entry = (0, np.array([60.0, 60.0]), 310, None, None)
        for bend in (False, True):
            for seed in range(12):
                clean, empty = rim_sample(
                    [image], entry, np.random.default_rng(seed), False
                )
                crop, target = rim_sample(
                    [image], entry, np.random.default_rng(seed), True, bend=bend
                )
                self.assertFalse(empty.any())
                self.assertTrue(
                    ((0 <= target) & (target <= 1 + np.finfo(np.float32).eps)).all()
                )
                diff = np.linalg.norm(crop.astype("f") - clean, axis=2)
                self.assertTrue((diff[target > 0.5] > 10).all())
                if not bend:
                    self.assertGreater(target.sum(), 1)

    def test_no_openings(self):
        images = np.zeros((4, 128, 128, 3), np.uint8)
        self.assertIsNone(RimScan.learn(images, images, 42, steps=1))

    def test_replacement_is_separate_from_fallback(self):
        old = {"a": [10, 2, 4], "b": [10, 0, 0]}
        record = {
            "limits": {"train": [1, 0.9], "val": [1, 0.8]},
            "images": {
                key: [10, {f"val_peak_{w}": [3, 6] for w in (1, 5, 9)}] for key in old
            },
        }
        rows = dict(policies(old, record))
        self.assertEqual(
            rows["val_peak_1_fallback"], {"a": [10, 2, 4], "b": [10, 3, 6]}
        )
        self.assertEqual(rows["val_peak_1_replace"]["a"], [10, 3, 6])
        self.assertEqual(old["a"], [10, 2, 4])
