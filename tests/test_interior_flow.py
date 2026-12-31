import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import interior_flow as flow
from normal_parts.interior_flow_results import compare


class InteriorTests(unittest.TestCase):
    def test_crop_edge_is_not_interior(self):
        im = np.zeros((100, 100, 3), "B")
        im[:, :75, 2] = 200
        mask = np.ones(im.shape[:2], bool)
        mask[40, 40] = False
        inside = flow.interior(im, mask)
        self.assertTrue(inside[50, 35])
        self.assertFalse(inside[40, 40])
        self.assertFalse(inside[0, 35])
        self.assertTrue(flow.interior(im, mask, guard=False)[0, 35])
        self.assertFalse(inside[50, 65])

    def test_require_coincident_peaks(self):
        mask = np.ones((90, 90), bool)
        fields = np.zeros((2, 30, 30))
        fields[0, 10, 10] = 2
        fields[1, 15, 15] = 2
        params = mask, lambda _: fields, np.ones(2)
        self.assertEqual(flow.proposals(None, params), ([2, 2, 0], []))
        fields[1, 10, 10] = 1
        self.assertFalse(flow.proposals(None, params)[1])
        fields[1, 10, 10] = 1.1
        fields[:, 10, 11] = 0.5
        with patch.object(flow, "learn", return_value=params):
            predict = flow.inspector(None)
        self.assertEqual(predict(None, ~mask).sum(), 18)
        self.assertIs(predict(None, mask), mask)

    def test_audit(self):
        record = {"limits": [1, 1], "test": {"x": [[2, 2, 2], [[8, 2, 4], [8, 3, 6]]]}}

        def check(old):
            return compare({"x": (8, [old])}, record)["x"][1]

        self.assertEqual(check([0, 0]), [[0, 0], [2, 4], [3, 6]])
        self.assertEqual(check([0, 1]), [[0, 1]] * 3)
        record["test"]["x"][1][1] = [8, 1, 6]
        with self.assertRaises(ValueError):
            check([0, 1])
        record["test"]["x"][1] = []
        with self.assertRaises(ValueError):
            check([0, 0])
