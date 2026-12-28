import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_span_residual import SpanResidual, detached, unexplained


class ResidualTests(unittest.TestCase):
    def test_require_separation_and_area(self):
        field = np.zeros((30, 80), "B")
        field[5:15, :30] = 1
        field[10:20, 60:] = 1
        field[7:12, 40:45] = 1
        field[22:24, 42:44] = 1
        expected = np.zeros_like(field, bool)
        expected[7:12, 40:45] = True
        np.testing.assert_array_equal(detached(field, 3), expected)

    def test_remove_short_fragments_and_select_largest(self):
        visible = np.zeros((50, 90), "B")
        visible[4:12, 10:65] = 1
        field = visible.copy()
        field[18:26, 18:26] = 1
        field[30:44, 44:58] = 1
        field[20:40, :4] = 1
        expected = np.zeros_like(field, bool)
        expected[30:44, 44:58] = True
        np.testing.assert_array_equal(unexplained(field, visible, 5), expected)

    @patch("normal_parts.site_span_residual.inspect")
    def test_vertical_output_and_calibration(self, inspect):
        bridge = SimpleNamespace(axis=1, width=2)
        visible = np.zeros((20, 30), "B")
        mask = np.zeros_like(visible, bool)
        mask[:2, :4] = True
        inspect.return_value = ((5, 35), visible, mask)
        model = SpanResidual.learn(None, bridge, [None])
        self.assertEqual(model.limit, 12)
        prior = np.zeros((40, 20), bool)
        self.assertFalse(model.predict(bridge, None, prior).any())
        mask[:5, :4] = True
        result = model.predict(bridge, None, prior)
        np.testing.assert_array_equal(result[5:35], mask.T)
        self.assertFalse(prior.any())
        self.assertIs(model.predict(bridge, None, result), result)
        inspect.return_value = None
        self.assertIsNone(SpanResidual.learn(None, bridge, [None]))
