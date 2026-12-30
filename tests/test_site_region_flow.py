import unittest

import numpy as np

from normal_parts import site_region_flow as flow


class RegionFlowTests(unittest.TestCase):
    def test_interiors_exclude_mixed_patches(self):
        ids = np.zeros((12, 12), "B")
        ids[:, 6:] = 1
        inside = flow.interior(ids)
        self.assertFalse(inside[:, 4:8].any())
        self.assertTrue(inside[:, [2, 9]].all())

    def test_separate_healthy_limits_per_region(self):
        ids = np.array([[0, 1], [1, 0]], "B")
        a = np.array([[1, 7], [9, 2]], "f")
        b = np.array([[4, 6], [1, 2]], "f")
        np.testing.assert_array_equal(flow.calibrate([a, b], ids), [[4, 9], [9, 4]])

    def test_alarms_must_agree_at_same_location(self):
        a = np.zeros((12, 12), "f")
        a[4, 4] = 2
        b = a.T.copy()
        b[4, 4] = 1
        b[7, 7] = 3
        valid = np.ones_like(a)
        one, both = flow.proposals(a, b, valid, a.shape)
        self.assertTrue(one[4, 4])
        self.assertIsNone(both)
        b[4, 4] = 1.5
        self.assertTrue(list(flow.proposals(a, b, valid, a.shape))[1][4, 4])
        valid[4, 4] = 0
        self.assertEqual(list(flow.proposals(a, b, valid, a.shape)), [None, None])
