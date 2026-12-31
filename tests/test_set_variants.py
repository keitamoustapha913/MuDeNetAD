import unittest
from unittest.mock import patch

import numpy as np
import torch

from set_variants import agreement_loss, fit_groups, mismatch, select


class VariantTest(unittest.TestCase):
    def test_loss_favors_balanced_agreement_over_collapse(self):
        z = torch.eye(3)[:, None, :].repeat(1, 2, 1)
        self.assertLess(float(agreement_loss(z)), float(agreement_loss(z[:1])))
        other = z.clone()
        other[:, 1] = other[:, 1].roll(1, 0)
        self.assertLess(float(agreement_loss(z)), float(agreement_loss(other)))

    def test_vote_preserves_ties(self):
        flags = mismatch(np.array([[0, 1, 1, 1], [1, 1, 2, 2], [3, 3, 3, 3]]))
        np.testing.assert_array_equal(flags, [[1, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]])

    def test_select_requires_agreement_and_nonconstant_predictions(self):
        x = np.ones((6, 2, 1), "f")

        def predictor(data, seed, k):
            labels = np.repeat((np.arange(6) % k)[:, None], 2, axis=1)
            if k == 4:
                labels[0, 0] = 1
            if k == 5:
                labels[:] = 0
            return lambda v: labels

        with patch("set_variants.fit_groups", side_effect=predictor):
            self.assertEqual(select(x, x, 7, [2, 3, 4, 5])[0], 3)
            self.assertIsNone(select(x, x, 7, [4, 5])[0])

    def test_learn_shared_groups_and_restore_rng(self):
        x = np.repeat(np.eye(3, dtype="f"), 30, axis=0)
        x = np.repeat(x[:, None], 2, axis=1)
        state = torch.get_rng_state()
        predict = fit_groups(x, 42, 3, 100)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(len(np.unique(predict(x))), 3)
        self.assertFalse(mismatch(predict(x)).any())
