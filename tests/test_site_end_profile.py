import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.site_bare_ends import EndProfile, outline, profiles


class EndProfileTest(unittest.TestCase):
    def setUp(self):
        self.pair = np.array([[30.0, 40.0], [90.0, 40.0]])
        self.span = SimpleNamespace(dense=(None, None, None, 10))
        self.bare = SimpleNamespace(
            match=Mock(return_value=(4, self.pair)), limit=2, width=14
        )
        self.image = np.zeros((80, 120, 3), np.uint8)
        self.model = EndProfile(Mock(return_value=torch.tensor([[3.0], [4.0]])), 2.0)
        self.mask = outline(self.image.shape[:2], self.pair, 10, 14)

    def review(self, prior):
        return self.model.predict(self.bare, self.span, self.image, prior)

    def test_require_two_free_tips(self):
        prior = np.ones_like(self.mask)
        np.testing.assert_array_equal(self.review(prior), self.mask)
        self.model.net.return_value = torch.tensor([[1.0], [9.0]])
        self.assertIs(self.review(prior), prior)

    def test_preserve_disjoint_or_smaller_warning(self):
        prior = ~self.mask
        self.assertIs(self.review(prior), prior)
        prior = self.mask.copy()
        prior[:, 60:] = False
        self.assertIs(self.review(prior), prior)
        self.model.net.assert_not_called()

    def test_no_proposals_needed_without_an_alarm(self):
        prior = np.zeros_like(self.mask)
        self.assertIs(self.review(prior), prior)
        self.bare.match.assert_not_called()

    def test_learn_absolute_brightness_around_the_tip(self):
        data = np.full((4, 2, 37, 49), 128, np.uint8)
        data[:, 0, :, :24] = 200
        data[:, 1, :, :24] = 60
        state = torch.get_rng_state()
        model = EndProfile.learn(data, 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        values = model.net(profiles(data)).reshape(-1, 2)
        self.assertTrue((values[:, 0] < 0).all())
        self.assertTrue((values[:, 1] > 0).all())
