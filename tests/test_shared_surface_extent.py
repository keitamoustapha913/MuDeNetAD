import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_surface_extent import (
    Extent,
    Inspector,
    calibrate,
    features,
    train,
)


class ExtentTests(unittest.TestCase):
    def setUp(self):
        self.z = np.ones((40, 40), "f")
        self.z[10:30, 10:30] = 3
        self.ref = np.zeros_like(self.z), np.ones_like(self.z)
        self.blank = np.zeros((100, 100), bool)
        self.original = self.blank.copy()
        self.original[10:90, 10:90] = True
        self.rank = Mock()
        self.rank.swap.references = {0: self.ref}
        self.rank.swap.limits = {0: {}}
        self.rank.swap.options.return_value = {"agree": self.original}
        self.extent = Extent(
            self.rank, lambda x: (x[:, 0] > 2) * 0.4, np.array([0.5, 0.3])
        )

    def test_features_track_boundary_even_for_full_crop(self):
        ((mask, x),) = features(self.z, self.ref)
        self.assertEqual(x.shape, (1600, 15))
        self.assertTrue(mask.all())
        self.assertEqual(x[0, 5], 1)
        self.assertEqual(x[20 * 40 + 20, 5], 20)
        self.assertTrue(np.all(x[:, 6:] == x[0, 6:]))

    def test_calibration_learns_separate_cuts(self):
        def predict(x):
            return np.where(x[:, 0] > 2, 0.8, 0.21)

        cuts = calibrate([(0, self.z, self.z > 2)], {0: self.ref}, predict)
        self.assertEqual(cuts[1], 0.25)
        self.assertGreater(cuts[0], cuts[1])
        self.assertIsNone(calibrate([(1, self.z, self.z > 2)], {0: self.ref}, predict))

    def test_empty_training_set(self):
        self.assertIsNone(train([(0, -self.z, self.z > 2)], {0: self.ref}, 42))

    def test_repeatable_training_preserves_rng(self):
        state = torch.get_rng_state()
        rows = [(0, self.z, self.z > 2)]
        x = next(features(self.z, self.ref))[1]
        a, b = [train(rows, {0: self.ref}, 42)(x) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(a, b)
        self.assertGreater(a[20 * 40 + 20], a[0])

    def test_preserve_existing_warning(self):
        self.assertIs(
            self.extent.options(None, self.original)["learned"], self.original
        )
        self.rank.swap.options.assert_not_called()

    def options(self):
        with (
            patch(
                "normal_parts.shared_surface_extent.groups",
                return_value=[(0, [(10, 10, 80, None)])],
            ),
            patch(
                "normal_parts.shared_surface_extent.swap.response",
                return_value=[self.z],
            ),
            patch(
                "normal_parts.shared_surface_extent.swap.triggers",
                return_value={"agree": self.z > 0},
            ),
        ):
            return self.extent.options(None, self.blank)

    def test_agreement_refined_and_empty_outline_falls_back(self):
        outputs = self.options()
        self.assertIs(outputs["prior"], self.original)
        self.assertIs(outputs["fixed"], self.original)
        self.assertTrue(outputs["learned"][50, 50])
        self.assertFalse(outputs["learned"][10, 10])
        self.assertFalse(self.blank.any())
        self.rank.options.assert_not_called()

    def test_rank_only_requires_both_checks(self):
        self.rank.swap.options.return_value = {"agree": self.blank}
        self.rank.options.return_value = {"core": self.original}
        self.rank.limits = {0: [2.0, 1.0]}
        self.rank.score.return_value = 2.0
        self.assertIs(self.options()["learned"], self.original)
        self.rank.score.return_value = 3.0
        self.assertLess(self.options()["learned"].sum(), self.original.sum())

    def test_ineligible_uses_previous_inspector(self):
        previous = Mock()
        previous.predict.return_value = self.original
        self.assertIs(Inspector(previous, None).predict(None), self.original)

    def test_eligible_starts_before_surface_checks(self):
        previous = Mock()
        previous.base.base.predict.return_value = self.blank
        extent = Mock()
        extent.options.return_value = {"learned": self.original}
        self.assertIs(Inspector(previous, extent).predict(None), self.original)
        extent.options.assert_called_once_with(None, self.blank)
