import unittest
from unittest.mock import patch

import numpy as np
import torch

from boundary_utility import decide, describe, fit, gain, review


class UtilityTest(unittest.TestCase):
    def setUp(self):
        self.prior = np.zeros((20, 20), bool)
        self.prior[5:15, 5:15] = True
        self.edited = self.prior.copy()
        self.edited[5] = False
        self.image = np.zeros((20, 20, 3), "B")
        self.image[self.edited] = 255

    def test_feature_evidence_and_signed_gain(self):
        x = describe(self.image, self.prior, self.edited)
        self.assertAlmostEqual(x[1], 0.1)
        self.assertAlmostEqual(x[-1], 0)
        self.assertGreater(x[-2], 1)
        self.assertGreater(gain(self.prior, self.edited, self.edited), 0)
        self.assertLess(gain(self.prior, self.edited, self.prior), 0)
        for mask in [self.prior, self.prior & False, ~self.prior]:
            with self.assertRaises(ValueError):
                describe(self.image, self.prior, mask)

    def test_learning_and_local_seed(self):
        examples = [([0.0] * 8, -0.25), ([1.0] * 8, 0.1)]
        before = torch.random.get_rng_state()
        model = fit(examples, 7, steps=100)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertLess(decide(model, [0.0] * 8), 0.5)
        self.assertGreater(decide(model, [1.0] * 8), 0.5)
        with self.assertRaises(ValueError):
            fit(examples[:1], 7)

    def test_accept_or_keep(self):
        with (
            patch("boundary_utility.proposals", return_value={"trim95": self.edited}),
            patch("boundary_utility.decide", return_value=0.7),
        ):
            choices = review(None, None, self.image, self.prior)
        self.assertIs(choices["utility"], self.edited)
        self.assertIs(choices["cautious"], self.prior)
        with patch("boundary_utility.decide") as decide_mock:
            review(None, None, self.image, self.prior & False)
            decide_mock.assert_not_called()
