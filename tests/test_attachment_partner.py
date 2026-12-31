import unittest

import numpy as np
import torch

from normal_parts.attachment import missing
from normal_parts.attachment_partner import Partners


def groups(pairs, n=3, m=3):
    return [
        side
        for i, j in pairs
        for side in ((np.zeros(n), i, None), (np.zeros(m), j, None))
    ]


class PartnerTests(unittest.TestCase):
    def test_learn_reindexed_rows_in_both_directions(self):
        rows = groups([(0, 2), (1, 3), (2, 0)], m=4)
        state = torch.get_rng_state()
        model = Partners.fit(rows, rows, 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        left = np.array([-5.0, 4.0, -5.0])
        right = np.array([-5.0, -6.0, -7.0, 3.0])
        self.assertEqual(missing([left, -abs(right)], -2, model), (1, 3))
        self.assertEqual(missing([-abs(left), right], -2, model), (0, 1))
        self.assertIsNone(missing([-abs(left), np.roll(right, 2)], -2, model))
        self.assertIsNone(model.predict((0, 5, 4, 3)))

    def test_conflicts_and_unreliable_validation_disable_prediction(self):
        rows = groups([(0, 2), (1, 0), (2, 1)])
        mismatch = groups([(0, 0), (1, 1), (2, 2)])
        self.assertIsNone(Partners.fit(rows, mismatch, 42))
        self.assertIsNone(Partners.fit(rows + mismatch, rows, 42))
        self.assertIsNone(Partners.fit([], rows, 42))
