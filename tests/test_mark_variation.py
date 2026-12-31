import unittest

import numpy as np

from normal_parts.mark_variation import variations
from normal_parts.mark_variation_check import record, summarize


class MarkVariationTests(unittest.TestCase):
    def test_seed_repeats_shapes_without_changing_originals(self):
        images = np.full((12, 100, 120, 3), 180, "B")
        area = np.zeros(images.shape[1:3], bool)
        area[10:-10, 10:-10] = True
        edits = list(variations(area, images))
        self.assertEqual(len(edits), len(images))
        self.assertGreater(len({mask.sum() for _, _, mask in edits}), 1)
        for (paint, shade, mask), again in zip(
            edits, variations(area, images), strict=True
        ):
            self.assertTrue(mask.any())
            self.assertFalse(mask[~area].any())
            self.assertLess(paint.min(), 180)
            self.assertLess(shade.min(), 180)
            for original, repeat in zip((paint, shade, mask), again, strict=True):
                np.testing.assert_array_equal(original, repeat)
        self.assertTrue((images == 180).all())

    def test_no_room_returns_no_examples(self):
        self.assertEqual(list(variations(np.zeros((20, 20), bool), [None])), [])

    def test_alarm_cutoff_uses_validation_only_and_ranking_is_independent(self):
        labels = np.array([False, True])
        rows = {
            "validation": {0: (2, False, None)},
            "healthy": {0: (4, False, None)},
            "real": {
                0: record(np.array([3, 2.5]), labels),
                1: record(np.array([0, 2]), labels),
                2: record(np.array([0, 3]), labels),
                3: record([], np.array([], bool)),
            },
        }
        report = summarize(rows)
        self.assertEqual(report["threshold"], 2)
        self.assertEqual(report["healthy"]["alarms"], 1)
        self.assertEqual(report["real"]["images"], 4)
        self.assertEqual(report["real"]["eligible"], 3)
        self.assertEqual(report["real"]["first"], 2)
        self.assertEqual(report["real"]["alarms"], 2)
        self.assertEqual(report["real"]["correct_alarms"], 1)
        self.assertEqual(report["real"]["median_inside"], 2.5)

    def test_empty_calibration_is_invalid(self):
        with self.assertRaises(ValueError):
            summarize({"validation": {0: (None, False, None)}})
