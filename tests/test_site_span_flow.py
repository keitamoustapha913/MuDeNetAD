import unittest

import numpy as np

from normal_parts import site_span_flow as flow


class SpanFlowTests(unittest.TestCase):
    def test_features_use_span_relative_color(self):
        strip = np.full((50, 9, 3), 120, "f")
        strip[21, 4] = 140
        data = flow.features((0, None, strip))
        self.assertEqual(data.shape, (14, 9, 18))
        np.testing.assert_array_equal(data[3, 4, :9], [120] * 3 + [140] * 3 + [20] * 3)
        self.assertIsNone(flow.features((0, None, strip[:36])))
        self.assertIsNone(flow.features(None))

    def test_ignore_edge_peak_and_follow_bend(self):
        field = np.zeros((8, 9), "f")
        field[0, 0] = 100
        field[3:5, 3:6] = 4
        field[3, 4] = 5
        self.assertEqual(flow.peak(field), (3, 4))
        path = np.arange(44) + 10
        row = (2, path, np.zeros((44, 9, 3)))
        out = flow.project(row, field, (60, 50))
        self.assertEqual(out.sum(), 6)
        self.assertTrue(out[30:33, 23].all())
        self.assertTrue(out[31:34, 24].all())
