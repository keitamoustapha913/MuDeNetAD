import unittest

import numpy as np

from normal_parts.site_span import decision, trace
from normal_parts.site_span_results import apply


class SpanTest(unittest.TestCase):
    def test_distance_and_visibility(self):
        limits = [80, 0.95, 1, 6]
        self.assertIsNone(decision([80, 1, 1, False], limits))
        self.assertIsNone(decision(None, limits))
        self.assertIsNone(decision([80, 0, 0, False], None))
        self.assertEqual(decision([30, 1, 1, False], limits), "scene")
        self.assertEqual(decision([80, 0.1, 0, False], limits), "span")
        self.assertEqual(decision([80, 0.1, 0, True], limits), "trace")
        self.assertEqual(decision([80, 0.1, 0, True], limits, "unverified"), "span")

    def test_unknown_color_and_short_fragments(self):
        patch = np.full((50, 120, 3), 10, np.uint8)
        patch[20:26, :10] = 200
        self.assertFalse(trace(patch, 6).any())
        patch[20:26] = 200
        np.testing.assert_array_equal(trace(patch, 6), patch[:, :, 0] > 10)

    def test_overlap_counts(self):
        old = {"p": {"k": [100, 1, 1]}}
        row = [[80, 0.1, 0, True], 90, 110, 1000, 60, 80]
        r = {"p": {"7": {"limits": [80, 0.95, 1, 6], "photos": {"k": row}}}}
        self.assertEqual(apply(old, r, "7")["p"]["k"], [100, 60, 80])
        row[0][0] = 10
        self.assertEqual(apply(old, r, "7")["p"]["k"], [100, 100, 1000])
        with self.assertRaises(ValueError):
            apply(old, {}, "7")
