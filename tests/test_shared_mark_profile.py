import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_mark_profile import (
    Profile,
    Review,
    connected,
    decisions,
    features,
    row,
)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.axis = np.array([0.0, -1.0, 1.0]) / np.sqrt(2)
        self.crop = np.full((80, 80, 3), [50, 80, 170], "B")

    def test_trace_follows_connected_cut_only(self):
        self.crop[38:42, 12:62, 2] = 70
        self.crop[25:28, 38:42, 2] = 70
        found = connected(self.crop, (40, 40), self.axis)
        self.assertTrue(found[40, 14])
        self.assertFalse(found[26, 40])

    def test_uniform_surface_has_no_trace(self):
        self.assertFalse(connected(self.crop, (40, 40), self.axis).any())

    def test_weak_window_and_context(self):
        model = Mock(limit=1)
        model.predict.return_value = np.array([2.0])
        sample = row(self.crop)
        descriptor = np.ones(12)
        descriptor[1] = 3
        with patch(
            "normal_parts.shared_mark_profile.features", return_value=descriptor
        ):
            self.assertEqual(
                decisions(sample, self.axis, np.full(4, 2), model), (False, True, True)
            )
            descriptor[3] = -1
            self.assertEqual(
                decisions(sample, self.axis, np.full(4, 2), model), (False, True, False)
            )
            model.predict.return_value = np.array([1.0])
            self.assertEqual(
                decisions(sample, self.axis, np.full(4, 2), model),
                (False, False, False),
            )

    def test_model_preserves_rng_and_excludes_validation_from_weights(self):
        state = torch.get_rng_state()
        crops = [self.crop] * 3
        a = Profile.learn(crops, [self.crop], self.axis, 42)
        b = Profile.learn(crops, [self.crop * 0], self.axis, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertGreater(a.positives, 0)
        for left, right in zip(a.net.parameters(), b.net.parameters(), strict=True):
            self.assertTrue(torch.equal(left, right))
        self.assertLessEqual(
            b.predict(features(row(self.crop * 0), self.axis))[0], b.limit + 1e-5
        )

    def test_prior_is_protected(self):
        prior = np.eye(80, dtype=bool)
        self.assertIs(Review([], {}, {}).options(None, prior)["joint"], prior)

    def test_abstention_keeps_pit(self):
        old = Mock()
        mask = np.eye(80, dtype=bool)
        old.masks.return_value = {"joint": mask}
        review = Review([], {1: old}, {1: None})
        with patch(
            "normal_parts.shared_mark_profile.groups",
            return_value=[(1, [(0, 0, 80, self.crop)])],
        ):
            out = review.options(self.crop, np.zeros_like(mask))
        for value in out.values():
            np.testing.assert_array_equal(mask, value)
