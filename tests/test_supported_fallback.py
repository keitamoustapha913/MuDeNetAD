import itertools
import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.supported_fallback import select
from normal_parts.supported_fallback_results import compare


class SupportedFallback(unittest.TestCase):
    def test_primary_short_circuit(self):
        primary = np.ones((4, 4), bool)
        predictor = Mock(side_effect=AssertionError)
        self.assertIs(primary, select(primary, predictor, predictor, predictor))
        predictor.assert_not_called()

    def test_every_combination_matches_area_replay(self):
        for areas in itertools.product((0, 2, 4), repeat=4):
            masks = [
                np.roll(np.arange(16) < a, 3 * i).reshape(4, 4)
                for i, a in enumerate(areas)
            ]
            primary, repeat, candidate, other = masks
            pred = select(
                primary,
                Mock(return_value=repeat),
                Mock(return_value=candidate),
                Mock(return_value=other),
            )
            if areas[0] or sum(a > 0 for a in areas[1:]) < 2:
                expected = primary
            elif areas[1]:
                expected = repeat
            else:
                expected = candidate if areas[2] <= areas[3] else other
            np.testing.assert_array_equal(pred, expected)
            truth = np.eye(4, dtype=bool)

            def counts(m, truth=truth):
                return [4, int((m & truth).sum()), int(m.sum())]

            rows, _ = compare({"k": 4}, [{"k": counts(m)} for m in masks])
            self.assertEqual(rows["supported"]["k"], counts(expected))

    def test_reject_bad_grids_or_counts(self):
        blank = np.zeros((4, 4), bool)
        with self.assertRaises(ValueError):
            select(blank, lambda: blank, lambda: blank.T, lambda: blank[:2])
        with self.assertRaises(ValueError):
            compare({"x": 2}, [{"x": [2, 1, 0]}] * 4)
        with self.assertRaises(ValueError):
            compare({"x": 2}, [{"x": [2, 0, 0]}] * 3 + [{}])
