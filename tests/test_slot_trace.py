import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.slot_trace import Trace, propagate, trace
from normal_parts.slot_trace_results import replay


class TraceTests(unittest.TestCase):
    def test_limit_growth_and_respect_gap(self):
        parts = np.zeros((20, 30), bool)
        parts[3, 1:] = True
        parts[3, 12] = False
        start = np.zeros_like(parts)
        start[3, 1] = True
        self.assertEqual(propagate(parts, start, 5).sum(), 6)
        self.assertEqual(propagate(parts, start, 25).sum(), 11)

    def test_displacement_required(self):
        atlas = SimpleNamespace(r=20, size=[3, 9], start=10, end=32)
        seen = np.zeros((41, 81), bool)
        seen[20, 50:73] = True
        self.assertIsNone(trace(atlas, seen, 0))
        seen[20:30, 60] = True
        result = trace(atlas, seen, 0)
        self.assertTrue(result[28, 60])
        self.assertTrue(result[20, 71])

    def test_exact_prior_required(self):
        model = Trace(None, None, None)
        mask = np.eye(3, dtype=bool)
        with patch.object(
            model, "options", return_value={"before": mask, "full": ~mask}
        ):
            np.testing.assert_array_equal(model.predict(None, mask), ~mask)
            other = np.fliplr(mask)
            self.assertIs(model.predict(None, other), other)

    def test_replay_checks_previous_trace(self):
        rows = {"a": {"x": [20, 2, 5]}}
        opts = {"before": [2, 5], "full": [1, 6]}
        data = {"a": {"images": {"x": [20, opts]}}}
        self.assertEqual(replay(rows, data, data)["a"]["x"], [20, 1, 6])
        self.assertEqual(replay(rows, data, data, "direction"), rows)
        opts["before"] = [1, 5]
        with self.assertRaises(ValueError):
            replay(rows, data, data)
