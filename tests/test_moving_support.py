import unittest

import numpy as np

from moving_support import METHODS, compact, decisions, support
from moving_support_report import archive, compare, load


class SupportTests(unittest.TestCase):
    def test_distance(self):
        x = np.array([[0.0], [2.0]])
        a = np.zeros((6, 1))
        b = np.full((6, 1), 10.0)
        confidence, radius = support(x, [a, b], 0)
        self.assertAlmostEqual(confidence, 0.8)
        self.assertEqual(radius, 2)
        self.assertEqual(support(x, [b, a], 1), (confidence, radius))

    def test_calibration(self):
        rows = {
            "validation/good/a": {"raw": 4, "hidden_density": 2},
            "test/good/a": {"raw": 3, "hidden_density": 3},
        }
        limits, bits = compact({"42": rows})["42"]
        self.assertEqual(bits["validation/good/a"], 0)
        self.assertTrue(bits["test/good/a"] & (1 << METHODS.index("union")))
        self.assertEqual(decisions({}, limits), 0)

    def test_replay(self):
        original = archive()
        for seed, data in load("moving_support_results.txt").items():
            stats = dict(compare(original, data, int(seed)))
            raw = stats["raw"]
            union = stats["union"]
            self.assertEqual(union[1:3], raw[1:3])
            self.assertEqual(union[5:7], raw[5:7])
            for i in [0, 3, 4, 7]:
                self.assertGreater(union[i], raw[i])
