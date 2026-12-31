import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import length_continuity as lc
from normal_parts.length_continuity_results import compare


class TestContinuity(unittest.TestCase):
    def test_learned_support_moves_with_reference(self):
        for start in [19, 35]:
            refs = np.zeros((2, 17, 60), "f")
            refs[:, 7:10, 4:start] = 160
            refs[1, 7:10, start : start + 15] = 160
            region = lc.support(refs)
            np.testing.assert_array_equal(region[1], np.arange(start, start + 15))
            self.assertLess(lc.interruption(refs[1], region), 0)
            contact = refs[0].copy()
            contact[region[2], start : start + 15] = 120
            contact[7:10, start : start + 4] = 200
            self.assertGreater(lc.interruption(contact, region), 0)

    def test_unusable_references(self):
        refs = np.zeros((2, 17, 60), "f")
        self.assertIsNone(lc.support(refs))
        refs[1, :4, 30:] = 200
        self.assertIsNone(lc.support(refs))
        self.assertIsNone(lc.calibrate([0] * 11))

    def test_selection_rejects_repeated_view(self):
        def pose(x, score):
            return np.array([score]), np.array([x, 20]), np.array([1, 0]), None

        args = (
            np.zeros((20, 20, 3), "B"),
            np.zeros((3, 6)),
            np.array([100, 160]),
            None,
        )
        with (
            patch.object(lc, "groups", return_value=[(0, [0]), (1, [1]), (1, [2])]),
            patch.object(lc, "align") as align,
        ):
            align.side_effect = [pose(0, 0.6), pose(90, 0.4), pose(10, 0.7)]
            self.assertIsNone(lc.select(*args))
            align.side_effect = [pose(0, 0.6), pose(90, 0.8), pose(10, 0.7)]
            pair, n = lc.select(*args)
            self.assertEqual(n, 3)
            self.assertEqual(pair[1][1][0], 90)

    def test_calibration_and_empty_only(self):
        scores = [-10, 10] * 6
        self.assertEqual(lc.calibrate(scores), [10, 20])
        base = {k: (10, [[0, 0]]) for k in "abc"}
        base["d"] = (10, [[4, 6]])
        record = {
            "scores": scores,
            "region": [[8], [40], [5, 11]],
            "images": {
                "a": [20, 2, 10, 7, 9],
                "b": [21, 3, 10, 7, 9],
                "c": [21, 2, 10, 7, 9],
                "d": [22, 2, 10, 7, 9],
            },
        }
        rows = compare(base, record)
        self.assertEqual(rows["a"][1], [[0, 0], [7, 9], [0, 0], [0, 0]])
        self.assertEqual(rows["b"][1], [[0, 0], [7, 9], [0, 0], [7, 9]])
        self.assertEqual(rows["c"][1], [[0, 0]] + [[7, 9]] * 3)
        self.assertEqual(rows["d"][1], [[4, 6]] * 4)
        for row in [[float("nan"), 2, 10, 7, 9], [21, 2, 10, 7, 6], [21, 2, 11, 7, 9]]:
            record["images"]["a"] = row
            with self.assertRaises(ValueError):
                compare(base, record)
