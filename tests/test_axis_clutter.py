import unittest

import numpy as np

from axis_clutter import consensus, refine_local
from recurring_axes import discover, periodic_peaks
from tests.test_recurring_axes import panels


class ClutterTest(unittest.TestCase):
    def test_stronger_interloper(self):
        x = np.zeros(188)
        walls = [12, 68, 123, 178]
        x[walls] = [2, 3, 4, 1]
        x[95] = 10
        self.assertIsNone(periodic_peaks(x))
        np.testing.assert_array_equal(consensus(x), walls)
        np.testing.assert_array_equal(refine_local(x, np.array(walls) + 1), walls)

    def test_missing_and_blank(self):
        x = np.zeros(188)
        self.assertIsNone(consensus(x))
        x[[12, 68, 178]] = 1
        self.assertIsNone(consensus(x))
        self.assertIsNone(refine_local(x, None))

    def test_clutter_in_validation(self):
        x = [5, 27, 49, 71, 93, 115]
        y = [7, 29, 51, 73]
        a = panels(x, y, 0)
        b = panels(x, y, 1)
        b[:, 40, :] = 255
        axes = discover(a, b, 42, clutter=True)
        self.assertIsNotNone(axes)
        for actual, expected in zip(axes, [x, y], strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_one_streak_can_create_two_neural_peaks(self):
        from axis_clutter import patch_consensus

        x = np.zeros(188)
        walls = [12, 68, 123, 179]
        x[walls] = [0.4, 0.44, 0.43, 0.11]
        x[92] = 0.22
        x[95] = 1.26
        self.assertIsNone(consensus(x))
        np.testing.assert_array_equal(patch_consensus(x), walls)

    def test_require_visible_evidence(self):
        from axis_clutter import confirm

        axis = np.array([12, 68, 123, 179])
        profile = np.zeros(188)
        profile[axis] = 1
        np.testing.assert_array_equal(confirm(axis, profile), axis)
        profile[68] = 0
        self.assertIsNone(confirm(axis, profile))
