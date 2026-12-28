import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_visible_link as vl


class VisibleLinkTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((9, 14, 3), np.uint8)
        self.bridge = SimpleNamespace(
            cut=80, axis=0, gap=10, width=1, orient=lambda x: x, options=lambda x: {}
        )
        self.model = vl.VisibleLink(self.bridge, (), 1, 2, 100)

    @patch.object(vl, "ends", return_value=[(0, 0, 2, 9), (12, 0, 2, 9)])
    def test_trace_interpolates_short_gap_and_stays_between_ends(self, _):
        self.im[4] = 180
        self.im[4, 6:8] = 0
        expected = np.zeros((9, 14), bool)
        expected[4, 2:12] = True
        np.testing.assert_array_equal(vl.pale(self.im, self.bridge, 100), expected)
        self.im[:, :, 0] = 90
        self.assertIsNone(vl.pale(self.im, self.bridge, 100))

    @patch.object(vl, "ends")
    def test_requires_two_separated_ends(self, ends):
        for boxes in ([], [(0, 0, 2, 9), (4, 0, 2, 9)]):
            ends.return_value = boxes
            self.assertIsNone(vl.pathvalues(self.im, self.bridge))

    def test_requires_calibration_and_bridge(self):
        self.assertIsNone(vl.VisibleLink.learn(None, [], [self.im], 7))
        self.assertIsNone(vl.VisibleLink.learn(object(), [], [], 7))

    @patch.object(vl.support, "thickness", return_value=1)
    @patch.object(vl.support, "select", return_value=0)
    @patch.object(vl.support, "proposal")
    def test_row_selection_and_pale_override(self, proposal, *_):
        prior = np.ones((9, 14), bool)
        rows, body, wire = (prior.copy() for _ in range(3))
        proposal.return_value = (2, None, 1, [rows, body])
        with patch.object(vl, "pale", return_value=wire) as trace:
            first, second, last = self.model.options(self.im, prior)
            self.assertIs(first, body)
            self.assertIs(second, rows)
            self.assertIs(last, rows)
            self.bridge.options = lambda x: {"missing": prior}
            self.model.options(self.im, ~prior)
            trace.assert_not_called()
            self.assertIs(self.model.options(self.im, prior)[-1], wire)
