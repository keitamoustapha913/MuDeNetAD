import unittest

import numpy as np
import torch

from normal_parts.path_shift import encode, strongest, supported
from normal_parts.path_shift_results import apply_shift


class TestShift(unittest.TestCase):
    def test_vertical_position(self):
        w = torch.ones(3, 2, 7)
        other = w.clone()
        other[:, 1] += 10
        torch.testing.assert_close(encode(w), encode(other))

    def test_run(self):
        self.assertEqual(strongest(np.array([2, 2, -1, 3])), (4, slice(0, 2)))
        self.assertEqual(strongest(np.zeros(4))[0], 0)

    def test_tracker_jump(self):
        w = torch.zeros(3, 2, 7)
        w[0, 1, 0] = 10
        self.assertFalse(supported(w, slice(0, 2)))
        self.assertTrue(supported(w, slice(1, 3)))

    def test_replay(self):
        old = {"a": [10, 0, 0], "b": [10, 2, 4]}
        record = {"images": {k: [10, {"learned": [8, 9]}] for k in old}}
        self.assertEqual(apply_shift(old, record), {"a": [10, 8, 9], "b": [10, 2, 4]})
        with self.assertRaises(ValueError):
            apply_shift({}, record)
