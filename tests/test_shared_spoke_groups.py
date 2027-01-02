import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import shared_spoke_groups as sg


class SpokeTests(unittest.TestCase):
    def test_pairs_cross_the_center(self):
        x = np.arange(8, dtype="f").reshape(1, 8, 1)
        np.testing.assert_array_equal(sg.group(x, 1), x)
        np.testing.assert_array_equal(sg.group(x, 2).ravel(), [2, 3, 4, 5])
        np.testing.assert_array_equal(sg.group(x, 8).ravel(), [3.5])
        for bad in (0, 3, 9):
            with self.assertRaises(ValueError):
                sg.group(x, bad)

    def test_rotation_permutates_evidence(self):
        x = np.random.default_rng(42).normal(size=(3, 5, 64, 7))
        for count in (1, 2, 4, 8, 16, 32, 64):
            np.testing.assert_allclose(
                sg.group(np.roll(x, 3, -2), count),
                np.roll(sg.group(x, count), 3, -2),
                atol=1e-8,
            )

    def test_selection_uses_weakest_reference(self):
        first = sg.Vote(1, None, 0.4, 0.9)
        second = sg.Vote(2, None, 0.5, 0.7)
        review = sg.Review(None, [first, second])
        self.assertIs(review.best, second)
        second.floor = first.floor
        self.assertIs(review.best, first)

    def test_learning_and_label_reversal(self):
        labels = np.tile([0, 1], (10, 1))
        x = np.broadcast_to(labels[:, :, None, None], (10, 2, 8, 4)).astype("f") * 255
        state = torch.get_rng_state()
        vote = sg.Vote.fit(x, labels, 8, 42, 2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(vote.accepts(x[0], labels[0]))
        self.assertFalse(vote.accepts(x[0], 1 - labels[0]))

    def test_prior_is_preserved(self):
        m = np.ones((8, 9), bool)
        self.assertIsNone(sg.Review.fit(None, [], [], 42))
        for value in sg.Review(None, []).options(None, m).values():
            self.assertIs(value, m)

    @patch.object(sg.sub, "probs", return_value=np.array([[0.9, 0.1], [0.8, 0.2]]))
    @patch.object(sg.sub, "profiles", return_value=(None, None))
    @patch.object(sg.roaming, "dense")
    def test_extra_and_substitution_use_different_masks(self, dense, *unused):
        prior = np.zeros((32, 32), bool)
        extra = np.eye(32, dtype=bool)
        area = ~extra
        model = Mock()
        model.types.moving.count = 1
        model.types.moving.template = np.zeros((7, 7))
        model.types.extra = 2.0
        model.options.return_value = [extra]
        model.types.options.return_value = [None, area]
        vote = Mock(floor=0.6)
        vote.accepts.return_value = True
        review = sg.Review(model, [vote])
        image = np.zeros((32, 32, 3), "B")
        for value, expected in [(2.0, area), (3.0, extra)]:
            dense.return_value = np.array([[4.0, value]]), np.zeros((1, 2, 2))
            self.assertIs(review.options(image, prior)["joint"], expected)
        vote.accepts.return_value = False
        self.assertIs(review.options(image, prior)["joint"], prior)
