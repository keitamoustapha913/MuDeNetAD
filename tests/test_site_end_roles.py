import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import site_end_roles as roles


class RoleTests(unittest.TestCase):
    def setUp(self):
        self.model = roles.Roles(
            np.array([50, 80]),
            8,
            None,
            Mock(return_value=torch.tensor([[[1.0], [-1.0]]])),
            1.0,
        )
        self.pair = np.array([[20.0, 40.0], [55.0, 40.0]])
        self.image = np.zeros((80, 120, 3), "B")
        self.rows = np.array([[80.0], [79.0], [81.0]])

    def test_require_exactly_one_supported_length(self):
        sizes = self.model.sizes
        self.assertEqual(roles.expected_length(self.rows, sizes), 50)
        self.assertIsNone(roles.expected_length(self.rows[:2], sizes))
        self.assertIsNone(
            roles.expected_length(np.vstack([self.rows, [[50]] * 3]), sizes)
        )

    def test_learned_endpoint_and_ambiguous_alternative(self):
        with (
            patch.object(roles.ends, "proposals", return_value=self.rows),
            patch.object(self.model, "match", return_value=(2.0, self.pair)),
        ):
            both, directed = self.model.predict(self.image, 0)
            self.assertTrue(both[40, 14] and both[40, 68])
            self.assertTrue(directed[40, 68])
            self.assertFalse(directed[40, 14] or directed[40, 75])
            self.model.classifier.return_value = torch.full((1, 2, 1), -1.0)
            a, b = self.model.predict(self.image, 0)
            np.testing.assert_array_equal(a, b)

    def test_validation_limit_and_small_alarm_protection(self):
        with (
            patch.object(roles.ends, "proposals", return_value=self.rows),
            patch.object(self.model, "match", return_value=(1.0, self.pair)) as match,
        ):
            self.assertEqual(self.model.predict(self.image, 20), (None, None))
            match.assert_not_called()
            self.assertEqual(self.model.predict(self.image, 0), (None, None))
            self.model.classifier.assert_not_called()

    def test_no_candidate_for_empty_contours_or_unqualified_inventory(self):
        self.assertIsNone(roles.Roles.learn([], [], [], 42))
        score, pair = self.model.match(self.image, np.empty((0, 6)))
        self.assertTrue(np.isneginf(score))
        self.assertIsNone(pair)

    def test_fit_roles_preserves_rng_and_repeats(self):
        patches = np.zeros((4, 2, 37, 49), "B")
        patches[:, 0] = 255
        state = torch.get_rng_state()
        x = torch.from_numpy(roles.features(patches))
        first = roles.fit_roles(patches, 7)(x)
        second = roles.fit_roles(patches, 7)(x)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        torch.testing.assert_close(first, second)
        self.assertTrue((first[:, 0] > first[:, 1]).all())
