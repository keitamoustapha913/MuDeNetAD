import unittest

import numpy as np

from normal_parts.orphan_body import project, segments, unmatched
from normal_parts.orphan_body_results import compare


class TestBody(unittest.TestCase):
    def test_isolate_body_without_anchor(self):
        field = np.zeros((80, 120))
        field[10:20, 10:65] = 1
        field[40:45, 30:70] = 1
        lines = segments(field, 10)
        self.assertEqual(len(lines), 2)
        area, ends = unmatched(lines, [[10, 25]])
        self.assertEqual(area, 200)
        mask = project((160, 240), ends, 10)
        self.assertTrue(mask[84, 50] and mask[84, 148])
        self.assertFalse(mask[84, 105])
        self.assertEqual(unmatched(lines, [[10, 25], [50, 84]]), (0, None))

    def test_compare(self):
        base = {"a": [10, 6, 150]}
        signals = {"a": [10, {"global": [4, 5]}]}
        record = {
            "limits": [1, 9],
            "minimum": 4,
            "images": {"a": [10, 7, 8, 15, [[2, 3], [12, 3]]]},
        }
        trigger = {
            "minimum": 4,
            "images": {"a": [10, 2, {"intact": [3, 1, 2]}]},
            "limits": {"intact": [1, 5]},
        }
        rows = compare(base, record, trigger, signals)
        self.assertEqual(rows["surface"]["a"], [10, 4, 5])
        self.assertEqual(rows["mid"]["a"], [10, 8, 15])
        self.assertEqual(rows["high"], base)
        trigger["minimum"] = 5
        with self.assertRaises(ValueError):
            compare(base, record, trigger, signals)
