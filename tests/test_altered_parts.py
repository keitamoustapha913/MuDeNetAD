import unittest

import numpy as np

from normal_parts.altered_parts import paste
from normal_parts.altered_parts_results import replay
from normal_parts.finish_gap import deficits, margin


class AlteredTests(unittest.TestCase):
    def test_paste_is_repeatable_and_preserves_background(self):
        tile = np.zeros((112, 112, 4), np.uint8)
        tile[36:76, 36:76] = 255
        crop = np.full((64, 64, 3), 49, np.uint8)
        image, mask = paste(tile, crop, np.random.default_rng(42))
        self.assertTrue((mask > 0).any() and (mask == 0).any())
        np.testing.assert_array_equal(image[mask == 0], crop[mask == 0])
        repeated = paste(tile, crop, np.random.default_rng(42))
        np.testing.assert_array_equal(repeated[0], image)
        np.testing.assert_array_equal(repeated[1], mask)

    def test_union_counts_shared_pixels_once(self):
        old = {"x": [40, 10, 20]}
        first = [[90, 3, 6], [40, 14, 30], [40, 5, 10]]
        second = [[40, 2, 4], [40, 6, 20], [40, 0, 0]]
        record = {"limits": [20, 3, 5], "changes": {"x": [first, second]}}
        rows = replay(old, record)
        self.assertEqual(rows["add"]["x"], [40, 25, 60])
        self.assertEqual(rows["touch"]["x"], [40, 19, 40])
        self.assertEqual(rows["majority"], rows["touch"])
        self.assertEqual(rows["confident"], old)
        second[2] = [40, 6, 6]
        with self.assertRaises(ValueError):
            replay(old, record)

    def test_margin_includes_good_and_excludes_logical(self):
        self.assertEqual(margin([20, 17, 20]), 0)
        rows = {
            "good/0": [0, 0, 20],
            "structural_anomalies/0": [20, 17, 20],
            "logical_anomalies/0": [20, 20, 20],
        }
        total, losses = deficits(rows | {"good/0": [0, 0, 0]}, rows)
        self.assertEqual(total, -340)
        self.assertEqual(sum(losses.values()), 340)
        with self.assertRaises(ValueError):
            deficits(rows, rows | {"good/0": [1, 0, 20]})
