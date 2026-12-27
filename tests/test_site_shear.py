import unittest

import numpy as np

from normal_parts.site_shear import connected, intrusion
from normal_parts.site_shear_results import verify


class ShearTests(unittest.TestCase):
    def test_only_connected_angles_crossing_seam(self):
        gap = np.array([1, 0, 0, 0, 0, 0, 0], bool)
        extra = np.array([0, 1, 0, 1, 0, 1, 1], bool)
        np.testing.assert_array_equal(connected(gap, extra), [1, 1, 0, 0, 0, 1, 1])
        self.assertFalse(connected(gap & False, extra).any())

    def test_evidence_inside_gap_on_same_component(self):
        z = np.zeros((3, 8, 18))
        z[0, 2, 0] = 150
        z[1, 3, 0] = 200
        z[2, 2, 1] = 180
        gaps = np.zeros((3, 8), bool)
        gaps[:, 2] = True
        np.testing.assert_array_equal(
            intrusion(z, gaps, 150), [[True], [False], [False]]
        )

    def test_reject_dropped_warning_and_impossible_growth(self):
        base = {"x": [10, 5, 7]}
        verify({"base": base, "new": {"x": [10, 6, 9]}}, base)
        for new in [{}, {"x": [10, 7, 8]}, {"x": [10, 4, 9]}]:
            with self.assertRaises(ValueError):
                verify({"base": base, "new": new}, base)
