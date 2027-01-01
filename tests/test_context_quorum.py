import unittest
from unittest.mock import patch

import numpy as np

from context_quorum import QuorumReview, combine
from context_quorum_report import audit, results


class QuorumTests(unittest.TestCase):
    def test_vote_requires_shared_pixels(self):
        a = np.eye(5, dtype=bool)
        self.assertFalse(combine([a, ~a]))
        self.assertFalse(combine([a]))
        b = np.zeros_like(a)
        b[0, 0] = True
        b[0, 4] = True
        votes = combine([a, b])
        self.assertEqual(votes["core2"].sum(), 1)
        np.testing.assert_array_equal(votes["grow2"], a)
        self.assertNotIn("grow3", votes)

    def test_live(self):
        class Model:
            def options(self, image):
                return [("mean", image)]

        m = Model()
        review = QuorumReview([(m, (0.6, "mean", 0))] * 3)
        mask = np.eye(6, dtype=bool)
        empty = np.zeros_like(mask)
        self.assertIs(review.refine(None, mask, "grow3"), mask)
        self.assertIs(review.refine(mask, empty, "grow4"), empty)
        np.testing.assert_array_equal(review.refine(mask, empty, "core3"), mask)

    def test_splits(self):
        class Model:
            pass

        for swap in (False, True):
            with (
                patch(
                    "context_gap_vote.VoteReview.learn", return_value=Model()
                ) as learn,
                patch("context_trial.trial", return_value={}) as trial,
                patch("context_trial.intact", return_value={}),
                patch("context_trial.penalized", return_value=(0.6, "mean", 0)),
            ):
                images = list(range(24))
                review = QuorumReview.learn(images, [], swap)
                self.assertEqual(len(review.members), 4)
                for j in range(4):
                    offset = 2 * (j // 2)
                    self.assertEqual(
                        learn.call_args_list[j].args[0][::6], images[offset::6]
                    )
                    split = 3 - offset if swap else 1 + offset
                    self.assertEqual(trial.call_args_list[j].args[1], images[split::6])

    def test_invalid_growth(self):
        with self.assertRaises(ValueError):
            audit({"core2": {"a": [2, 1, 2]}, "grow2": {"a": [2, 2, 2]}}, 0)

    def test_replay(self):
        self.assertEqual(len(list(results())), 12)
