import unittest

import numpy as np

from normal_parts.change_support import candidates, maps
from normal_parts.change_support_results import compare


class SupportTests(unittest.TestCase):
    def test_outside_scores_cannot_affect_inside(self):
        mask = np.ones((32, 32), bool)
        mask[6:16, 6:16] = False
        values = np.where(mask, 2.0, 999.0).astype("f")
        for field in maps(values, mask):
            np.testing.assert_allclose(field[mask], 2.0)
            self.assertTrue((field[~mask] == 0).all())

    def test_agreement_requires_overlapping_regions_and_both_limits(self):
        mask = np.ones((32, 32), bool)
        left = np.zeros((8, 8), "f")
        left[1, 2] = 3
        right = left[::-1]
        limits = np.ones((2, 3))
        options = list(candidates(([left] * 3, [left, right, left / 3]), limits, mask))
        self.assertEqual(options[0].sum(), 16)
        self.assertIsNone(options[1])
        self.assertIsNone(options[2])

    def test_recount_replaces_rectangle_only(self):
        base = {"a": (5, [[0, 0], [0, 0]]), "b": (5, [[0, 0], [1, 1]])}
        previous = {"a": (5, [[3, 4]]), "b": (5, [[1, 1]])}
        row = [5, [[2] * 3, [2] * 3], [[2, 2], None, None]]
        record = {"42": {"limits": [[1] * 3, [1] * 3], "images": {"a": row, "b": row}}}
        result = compare(base, previous, record, 42)
        self.assertEqual(result["a"][1], [[3, 4], [2, 2], [0, 0], [0, 0], [3, 4]])
        self.assertEqual(result["b"][1], [[1, 1]] * 5)
        row[1][1][0] = 1
        with self.assertRaises(ValueError):
            compare(base, previous, record, 42)

    def test_wide_mask_requires_independent_fine_peak(self):
        base = {"a": (8, [[0, 0], [0, 0]])}
        previous = {"a": (8, [[2, 4]])}
        row = [8, [[1, 2, 2], [1, 3, 2]], [None, [6, 7], None]]
        record = {"42": {"limits": [[1] * 3, [1] * 3], "images": {"a": row}}}
        self.assertEqual(compare(base, previous, record, 42)["a"][1][-1], [2, 4])
        row[1][0][0] = 1.01
        self.assertEqual(compare(base, previous, record, 42)["a"][1][-1], [6, 7])
