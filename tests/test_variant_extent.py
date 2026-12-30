import unittest

import numpy as np

from normal_parts.variant_extent import discover, masks, measurements
from normal_parts.variant_extent_results import extend


class VariantExtent(unittest.TestCase):
    def test_learn_axis_without_category(self):
        images = np.zeros((24, 80, 40, 3), dtype="f")
        self.assertIsNone(discover(images, 42))
        for lo, hi in [(20, 33), (45, 60), (68, 70)]:
            images[:12, lo:hi, 12:28, 0] = 0.8
            images[12:, lo:hi, 12:28, 2] = 0.8
        for turn in range(4):
            rotated = np.ascontiguousarray(np.rot90(images, turn, (1, 2)))
            found = discover(rotated, 42)
            self.assertIsNotNone(found)
            _, ids, rotation, layout, _ = found
            self.assertEqual(len(set(ids)), 2)
            self.assertEqual((turn + rotation) % 4, 0)
            self.assertEqual(layout[:4], (20, 33, 45, 60))

    def test_empty_and_turned_are_separate_from_conflicts(self):
        layout = (20, 33, 45, 60, 20, 3, 70)
        p = np.zeros((4, 80, 3))
        p[:, :20, 0] = 1
        p[:, 20:, 1] = 1
        p[3] = [1, 0, 0]
        q = np.eye(8)[[0, 1, 3, 0]]
        front, conflict = measurements(p, q, layout)
        np.testing.assert_array_equal(front, [20, 20, 20, 70])
        np.testing.assert_array_equal(conflict, [False, True, False, False])
        opts = masks(np.zeros((80, 40, 3)), layout, np.full(80, 16), 20, 20, True)
        self.assertTrue(opts[2][37, 20])
        self.assertFalse(opts[3][37, 20])
        self.assertFalse(opts[0].any())
        np.testing.assert_array_equal(opts[1], opts[3])

    def test_recount_checks_subsets(self):
        base = {"a": (5, [[1, 4]])}
        extra = [[0, 0], [4, 6], [4, 8], [4, 6]]
        record = {
            "score": 0.9,
            "counts": [12, 12],
            "turns": 0,
            "layout": [20, 33, 45, 60, 20, 3, 70],
            "limits": [19, 20, 21],
            "images": {"a": [5, 20, True, extra]},
        }
        self.assertEqual(extend(base, record)["a"][1][1], [1, 4])
        extra[2] = [3, 9]
        with self.assertRaises(ValueError):
            extend(base, record)
