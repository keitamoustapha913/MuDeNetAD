import unittest

import numpy as np

from masked_threshold import BINS, quantize, sweep


class ThresholdTests(unittest.TestCase):
    def test_strict_limit_and_healthy_counts(self):
        field = np.array([[0, 1, 1.001, 2]], dtype="f")
        levels = quantize(field, 1.0)
        np.testing.assert_array_equal(levels > BINS, field > 1.0)
        healthy = np.array([[0, 0, 0, 1.5]], dtype="f")
        rows = [
            (levels, np.array([[False, True, True, True]])),
            (quantize(healthy, 1.0), np.zeros_like(healthy, bool)),
        ]
        actual, n, good, control, best, clear = sweep(rows)
        self.assertEqual((actual, n, good), (3, 1, 1))
        self.assertEqual(control[1:5], [2, 3, 1, 1])
        self.assertEqual(best[1:5], [3, 4, 1, 1])
        self.assertEqual(clear[1:5], [1, 1, 1, 0])

    def test_no_defects_or_invalid_limit_rejected(self):
        with self.assertRaises(ValueError):
            sweep([])
        with self.assertRaises(ValueError):
            quantize(np.ones(1), 0)
