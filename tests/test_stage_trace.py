import sys
import unittest

import numpy as np

from normal_parts.stage_trace import trace
from normal_parts.stage_trace_results import SEEDS, audit


class Nested:
    __module__ = "normal_parts.fake"

    def predict(self, image):
        return image[:, :, 0] > 0


class Outer:
    __module__ = "normal_parts.fake"

    def predict(self, image):
        result = Nested().predict(image)
        result[0, 0] = True
        return result


class TraceTest(unittest.TestCase):
    def test_return_snapshots(self):
        before = sys.getprofile()
        mask, events = trace(Outer(), np.zeros((3, 4, 3)))
        self.assertIs(sys.getprofile(), before)
        self.assertEqual([x[0] for x in events], ["Nested", "Outer"])
        self.assertFalse(events[0][1].any())
        np.testing.assert_array_equal(events[1][1], mask)

    def test_final_comparison(self):
        reference = {"a": [[1, 128, 1024], [0, 2, 1], [1, 0, 1]]}
        rows = {
            seed: {"a": [["Stage", row]]}
            for seed, row in zip(SEEDS, ([2, 1, 1], [2, 0, 2], [2, 1, 2]), strict=True)
        }
        audit(rows, reference)
        rows["1017"]["a"][0][1] = [2, 0, 2]
        with self.assertRaises(ValueError):
            audit(rows, reference)
