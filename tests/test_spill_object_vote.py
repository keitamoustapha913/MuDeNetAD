import unittest
from unittest.mock import Mock

import numpy as np

from spill_object_vote import SpillVote, agreed


class SpillVoteTests(unittest.TestCase):
    def setUp(self):
        self.a = np.arange(100) < 55
        self.b = np.arange(100) < 60
        self.limits = [[20, 40], [25, 45], [20, 35], [20, 40]]

    def test_vote_precedes_area_check(self):
        masks = [self.a, self.b, None, None]
        np.testing.assert_array_equal(agreed(masks, self.limits, 80), self.a)
        self.assertIsNone(agreed(masks, self.limits, 50))
        self.assertIsNone(agreed([self.a, None, None, None], self.limits, 80))
        self.assertIsNone(agreed([self.a, ~self.a, None, None], self.limits, 80))
        self.assertIsNone(agreed(masks, [[20, 55]] * 4, 80))

    def test_uncertain_or_missing_proposal_preserves_prior(self):
        models = [
            Mock(areas=v, propose=Mock(return_value=m))
            for v, m in zip(self.limits, [self.a, self.b, None, None], strict=True)
        ]
        vote = SpillVote(models)
        empty = np.zeros_like(self.a)
        self.assertIs(vote.predict(None, empty), empty)
        models[0].propose.assert_not_called()
        self.assertIs(vote.predict(None, self.a), self.a)
        np.testing.assert_array_equal(vote.predict(None, self.b), self.a)

    def test_duplicate_seed(self):
        with self.assertRaises(ValueError):
            SpillVote.fit(None, None, [7, 7])
