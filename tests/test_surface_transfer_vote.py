import unittest
from unittest.mock import Mock

import numpy as np

from surface_transfer_masks import decode, encode
from surface_transfer_vote import SurfaceVote, vote


class VoteTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.eye(9, dtype=bool)
        self.blank = np.zeros_like(self.mask)

    def test_require_distinct_seeds_and_pixels(self):
        a, b = self.mask, self.blank
        other = np.fliplr(a)
        groups = {42: [a, a, a], 7: [b, b, other]}
        expected = a & other
        np.testing.assert_array_equal(vote(groups), expected)
        self.assertFalse(vote(groups, True).any())
        with self.assertRaises(ValueError):
            vote({42: [a, a, a]})
        with self.assertRaises(ValueError):
            SurfaceVote.fit(None, None, [42, 42])

    def test_live_and_saved_mask_agreement(self):
        groups = {
            42: [self.mask, self.blank, self.blank],
            7: [self.blank, self.mask, self.blank],
        }
        nets = {
            s: [Mock(predict=Mock(return_value=m)) for m in masks]
            for s, masks in groups.items()
        }
        live = SurfaceVote(nets)
        self.assertIs(live.predict(None, self.mask), self.mask)
        nets[42][0].predict.assert_not_called()
        saved = {
            s: [decode(encode(m), m.shape) for m in masks]
            for s, masks in groups.items()
        }
        np.testing.assert_array_equal(vote(saved), live.predict(None, self.blank))
        np.testing.assert_array_equal(vote(saved), self.mask)

    def test_invalid_length(self):
        with self.assertRaises(ValueError):
            decode(encode(self.mask), (90, 90))

    def test_change_matches_direct_recount(self):
        from surface_transfer_joint import change

        groups = {
            k: [12, 3, 4, 2, 1, 25.0, 3, 0]
            for k in ("combined", "structural_anomalies")
        }
        change(groups, [4, 0, 0], [4, 3, 4])
        self.assertEqual(groups["combined"], [12, 6, 8, 2, 2, 62.5, 3, 0])
        change(groups, [0, 0, 0], [0, 0, 2])
        self.assertEqual(groups["structural_anomalies"], [12, 6, 10, 2, 2, 62.5, 3, 1])
        with self.assertRaises(ValueError):
            change(groups, [4, 0, 0], [5, 4, 4])

    def test_recorded_joint_control(self):
        from surface_transfer_joint import baseline, totals

        groups, old = baseline()
        self.assertEqual(totals(groups)["structural_anomalies"][2:], (17, 575, 0))
        for key in ("066", "069"):
            self.assertEqual(old["breakfast_box"]["structural_anomalies/" + key][2], 0)
