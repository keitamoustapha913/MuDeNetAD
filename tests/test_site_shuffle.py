import unittest

import numpy as np
import torch

from normal_parts.site_shuffle import Shuffle, candidates, confirm, features, peaks


class TestShuffle(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((48, 64, 3), "B")
        self.prior = np.zeros(self.im.shape[:2], bool)
        self.p = np.zeros((12, 16), "f")
        self.p[5:8, 5:8] = 10

    def test_scale_votes(self):
        for count in range(5):
            limits = peaks(self.p)
            limits[:count] -= 0.1
            actual = candidates(self.p, limits, self.prior)
            self.assertEqual(
                [bool(x.any()) for x in actual], [count >= k for k in (1, 2, 3)]
            )
            for m in actual:
                self.assertEqual(m.shape, self.prior.shape)

    def test_position_can_explain_a_patch(self):
        model = torch.nn.Linear(11, 1)
        with torch.no_grad():
            model.weight.zero_()
            model.weight[0, -1] = 2
            model.bias.fill_(2)
        params = (model, torch.zeros(11), torch.ones(11))
        self.assertLess(confirm(self.im, params, self.p), 0)
        with torch.no_grad():
            model.weight.zero_()
        self.assertEqual(confirm(self.im, params, self.p), 2)

    def test_prior_protected(self):
        self.prior[5, 5] = True
        masks = Shuffle(None, None).options(self.im, self.prior)
        self.assertEqual(len(masks), len(Shuffle.names))
        self.assertTrue(all(m is self.prior for m in masks))

    def test_small_input(self):
        self.assertIsNone(Shuffle.learn([], [], 7))
        self.assertIsNone(Shuffle.learn([self.im[:3]], [self.im], 7))
        self.assertEqual(features(self.im).shape, (12, 16, 11))

    def test_uniform_images_have_no_alarm(self):
        model = Shuffle.learn([self.im], [self.im], 42)
        masks = model.options(self.im, self.prior)
        self.assertEqual(len(masks), len(Shuffle.names))
        self.assertFalse(any(m.any() for m in masks))
