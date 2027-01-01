import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_flares import Flare, Inspector, paint, profiles, train_network


class TestFlares(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((80, 80, 3), "B")
        self.prior = np.zeros(self.im.shape[:2], bool)
        self.mat = np.array([[1.0, 0.0, -15], [0.0, 1.0, -15]])
        self.width = np.zeros(25, "f")
        self.width[6:13] = 11

    def test_select_end_and_return_to_original_coordinates(self):
        a, b = [
            paint(self.width, self.mat, flip, self.prior.shape)
            for flip in (False, True)
        ]
        self.assertTrue(a[40, 22])
        self.assertFalse(a[40, 58])
        self.assertFalse((a & b).any())
        np.testing.assert_array_equal(a[:, 1:], b[:, 1:][:, ::-1])

    def test_rotation_preserves_width_profile_up_to_reversal(self):
        im = self.im.copy()
        im[36:44, 23:57, 2] = 180
        im[30:50, 23:28, 2] = 180
        parts = SimpleNamespace(typical=332, threshold=50, count=1)
        w = profiles(im, parts)[0][0]
        u = profiles(np.rot90(im), parts)[0][0]
        self.assertLess(min(np.max(abs(w - u)), np.max(abs(w - u[::-1]))), 0.1)

    def test_decline_flat_and_empty_examples(self):
        self.assertIsNone(train_network(np.ones((4, 51)), 42, True))
        self.assertIsNone(Flare.learn(None, [], [], 42))
        base = Mock()
        base.predict.return_value = self.prior
        self.assertIs(Inspector(base, None).predict(self.im), self.prior)

    def test_protect_prior_and_require_strict_improvement(self):
        model = Flare(None, None, 1, self.width, 4)
        model.rank = Mock(return_value=(4, (self.width, self.mat, True)))
        self.assertIs(model.options(self.im, self.prior)["complete"], self.prior)
        model.rank.return_value = (5, (self.width, self.mat, True))
        self.prior[1, 2] = True
        out = model.options(self.im, self.prior)["complete"]
        self.assertTrue(out[1, 2] and out[40, 58])
        self.assertEqual(self.prior.sum(), 1)
        self.prior[:2] = True
        model.rank.reset_mock()
        self.assertIs(model.options(self.im, self.prior)["complete"], self.prior)
        model.rank.assert_not_called()

    @patch("normal_parts.shared_flares.profiles")
    def test_reverse_candidate_maps_to_corresponding_item(self, extract):
        extract.return_value = [
            (np.arange(51), self.mat),
            (np.arange(51) + 10, self.mat + 1),
        ]
        net = Mock(return_value=torch.zeros(4, 26))
        net.return_value[3, 0] = 10
        model = Flare(None, net, 1, self.width, 1)
        score, (_, affine, reverse) = model.rank(self.im)
        self.assertEqual(score, 10)
        self.assertEqual(reverse, 1)
        np.testing.assert_array_equal(affine, self.mat + 1)
        np.testing.assert_array_equal(
            net.call_args.args[0][3].numpy(), np.arange(51)[::-1] + 10
        )
