import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_roles import (
    Roles,
    RolesReview,
    detect,
    grow,
    leaves,
    recurring_lengths,
    signature,
)


class RolesTests(unittest.TestCase):
    def test_discovers_three_roles_without_count_labels(self):
        for seed in (42, 7):
            rng = np.random.default_rng(seed)
            centers = np.array([[0, 0], [0, 2], [5, 4]])
            order = np.stack([rng.permutation([0, 1, 1, 2, 2, 2]) for _ in range(120)])
            x = centers[order] + rng.normal(0, 0.05, (*order.shape, 2))
            state = torch.get_rng_state()
            tree = grow(x[:100], x[100:], seed)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertEqual(sorted(leaves(tree)), [1, 2, 3])
            for row in x[100:]:
                self.assertFalse(detect(tree, row).any())
            anomalous = centers[[0, 0, 1, 2, 2, 2]]
            expected = np.array([True, True, False, False, False, False])
            self.assertFalse(detect(tree, anomalous, depth=1).any())
            np.testing.assert_array_equal(detect(tree, anomalous), expected)
            perm = rng.permutation(len(expected))
            np.testing.assert_array_equal(detect(tree, anomalous[perm]), expected[perm])

    def test_inconsistent_validation_stops_split(self):
        x = np.tile(np.array([[[-1.0], [1.0]]]), (40, 1, 1))
        v = x[:4].copy()
        v[0, 0] = 1
        self.assertEqual(grow(x, v, 42), 2)

    def test_confidence(self):
        tree = (None, 0.9, 1, [1, 1])
        with patch(
            "normal_parts.shared_roles.probs",
            return_value=np.array([[0.7, 0.3], [0.99, 0.01]]),
        ):
            self.assertFalse(detect(tree, np.ones((2, 2))).any())
            self.assertTrue(detect(tree, np.ones((2, 2)), conf=False).all())

    def test_number_of_lengths_independent_of_modes(self):
        with (
            patch(
                "normal_parts.shared_roles.lc.discover_sizes",
                return_value=np.array([100, 130]),
            ),
            patch(
                "normal_parts.shared_roles.lc.groups",
                side_effect=lambda r, s: list(range(r)),
            ),
        ):
            self.assertEqual(recurring_lengths([3, 3, 2, 3])[1], 3)
            self.assertIsNone(recurring_lengths([1, 1, 2, 2]))

    def test_radial_signature(self):
        im = np.full((64, 64), 80, "B")
        a = signature(im, np.array([[24, 24], [32, 32]]), [4, 6])
        np.testing.assert_array_equal(a[:, :16], 80)
        np.testing.assert_array_equal(a[:, 16:-1], 0)
        np.testing.assert_array_equal(a[:, -1], [4, 6])

    def test_no_override(self):
        self.assertIsNone(Roles.learn([], [], 7))
        prior, model = Mock(), Mock()
        old = np.eye(10, dtype=bool)
        prior.predict.return_value = old
        self.assertIs(RolesReview(prior, model).predict(None), old)
        model.options.assert_not_called()
        model.options.return_value = [("nested", old)]
        prior.predict.return_value = np.zeros_like(old)
        self.assertIs(RolesReview(prior, model).predict(None), old)
