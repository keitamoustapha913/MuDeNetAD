import unittest

import numpy as np

from profile_vote import combine, resize


class VoteTest(unittest.TestCase):
    def test_strict_majority_and_priority(self):
        ballots = np.zeros((14, 3, 7, 8), bool)
        ballots[:7, 0, 1, 1] = True
        ballots[:8, 1:, 1, 1] = True
        local = np.zeros((3, 7, 8), bool)
        local[:2, 4, 4] = True
        result = combine(ballots, local)
        self.assertFalse(result["majority"][0].any())
        self.assertTrue(result["majority"][1, 1, 1])
        np.testing.assert_array_equal(result["local_first"][:2], local[:2])
        np.testing.assert_array_equal(result["local_first"][2], result["majority"][2])
        self.assertFalse(result["majority_first"][1, 4, 4])

    def test_near_consensus_counts_only_interior_measurements(self):
        ballots = np.zeros((14, 1, 5, 5), bool)
        ballots[::2, 0, 1, 1] = True
        ballots[1:12:2, 0, 3, 3] = True
        result = combine(ballots, np.zeros((1, 5, 5), bool))
        self.assertEqual(result["near"].sum(), 1)
        self.assertTrue(result["near"][0, 3, 3])
        self.assertEqual(resize(result["near"][0], (7, 11)).shape, (7, 11))
