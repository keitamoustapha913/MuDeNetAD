import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.peak_consensus import (
    ConsensusInspector,
    candidate,
    confirm_at_peak,
    window,
)


class PeakConsensusTest(unittest.TestCase):
    def setUp(self):
        self.pair = Mock()
        self.pair.models = [Mock(), Mock()]
        self.pair.limits = [[12, 4, 1], [10, 5, 1]]
        self.scores = [(8, 2), (9, -1)]
        self.field = np.zeros((100, 100), "f")
        self.field[20, 20] = 8
        self.other = self.field.copy()
        self.other[80, 80] = 9

    def test_bounds(self):
        self.assertEqual(candidate(self.scores, self.pair.limits), (0, [4, 5]))
        self.assertIsNone(candidate(self.scores, [[12, 0, 0], [10, 5, 1]]))
        self.assertIsNone(candidate([(8, 0.6), (9, -1)], self.pair.limits))
        self.assertIsNone(candidate([(8, 2), (5, 3)], self.pair.limits))

    def test_border(self):
        a = np.ones_like(self.field)
        self.assertEqual(window(a, (0, 0)).sum(), 441)
        self.assertEqual(window(a, (99, 99)).sum(), 441)
        self.assertEqual(window(a, (50, 50)).sum(), 1681)

    def check(self, second, z, body):
        with (
            patch(
                "normal_parts.peak_consensus.votes",
                side_effect=[{"average": self.field}, {"average": second}],
            ),
            patch(
                "normal_parts.peak_consensus.evaluate_context",
                side_effect=[(np.ones(2), self.field > 0), (np.array(z), body)],
            ) as context,
        ):
            mask = confirm_at_peak(None, self.pair, self.scores)
            if context.call_count == 2:
                self.assertEqual(context.call_args.args[1][80, 80], 0)
            return mask

    def test_distractor(self):
        np.testing.assert_array_equal(
            self.check(self.other, [1, 1], self.other > 0), self.field > 0
        )
        self.assertIsNone(self.check(self.other, [1, 0], self.other > 0))
        self.assertIsNone(self.check(self.other, [1, 1], self.other > 8))
        self.other[20, 20] = 4
        self.assertIsNone(self.check(self.other, [1, 1], self.other > 0))

    def test_preserve_controls(self):
        prior = Mock()
        inspector = ConsensusInspector(prior, self.pair)
        mask = self.field > 0
        prior.predict.return_value = mask
        self.assertIs(inspector.predict(None), mask)
        self.pair.evaluate.assert_not_called()
        prior.predict.return_value = ~np.ones_like(mask)
        self.pair.evaluate.return_value = ({"limit_primary": mask}, [(8, 2), (9, 2)])
        self.assertIs(inspector.predict(None), mask)
