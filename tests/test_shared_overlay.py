import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_overlay as study


class OverlayTest(unittest.TestCase):
    def test_edit_is_reproducible_and_preserves_input(self):
        image = np.full((80, 80, 3), 80, "B")
        a, m = study.veil(image, np.random.default_rng(42))
        b, n = study.veil(image, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(m, n)
        self.assertTrue((image == 80).all())
        self.assertTrue(m.any() and (~m).any())
        self.assertGreater(a[m].mean(), a[~m].mean())

    def test_outline_excludes_disconnected_and_background_pixels(self):
        z = np.full((40, 40), -3, "f")
        z[5:13, 5:13] = 5
        z[24:32, 24:32] = 2
        m = study.outline(z, 0, 80)
        self.assertTrue(m[17, 17])
        self.assertFalse(m[56, 56])
        self.assertFalse(study.outline(z, 5, 80).any())

    def test_reviewer_learns_patterns_and_respects_rotations(self):
        healthy = np.zeros((4, 40, 40), "f")
        healthy[:, :, :4] = 6
        edits = np.zeros_like(healthy)
        edits[:, :, 17:23] = 6
        state = torch.get_rng_state()
        net = study.train(healthy, edits, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertGreater(
            study.score(net, edits).min(), study.score(net, healthy).max()
        )
        np.testing.assert_allclose(
            study.score(net, edits),
            study.score(net, np.rot90(edits, axes=(1, 2))),
            rtol=1e-5,
        )

    def test_cutoff_is_selected_using_synthetic_truth(self):
        z = np.zeros((1, 40, 40), "f")
        z[:, 5:34, 5:34] = 1
        z[:, 14:24, 14:24] = 5
        truth = study.outline(z[0], 2, 80)
        with (
            patch.object(study, "train", return_value=None),
            patch.object(study, "review", return_value=[1.0]),
        ):
            check = study.Check.calibrate([], None, z, z, [truth], 7)
        self.assertGreater(check.level, 0)
        self.assertFalse(dict(check.patches(z[0], 80, check.limit)))
        found = dict(check.patches(z[0], 80, check.limit + 1))
        np.testing.assert_array_equal(found["joint"], truth)
        self.assertGreater(found["fixed"].sum(), truth.sum())

    def test_prior_is_never_replaced_and_empty_crops_are_skipped(self):
        check = study.Check([], None, [], 0, 0, 0)
        with patch.object(study, "groups", return_value=[]) as groups:
            prior = np.eye(10, dtype=bool)
            self.assertIs(check.options(None, prior)["joint"], prior)
            groups.assert_not_called()
            self.assertFalse(check.options(None, ~np.ones_like(prior))["joint"].any())

    def test_overlapping_crops_are_combined_without_mutating_prior(self):
        z = np.ones((2, 40, 40), "f")
        check = study.Check([], None, [], 2, 0, 0)
        row = [(0, 0, 8, None), (4, 4, 8, None)]
        prior = np.zeros((12, 12), bool)
        with (
            patch.object(study, "groups", return_value=[(0, row)]),
            patch.object(study.surface, "response", return_value=z),
            patch.object(study, "review", return_value=[1.0, 1.0]),
        ):
            masks = check.options(None, prior)
        self.assertEqual(masks["joint"].sum(), 112)
        self.assertFalse(prior.any())
        self.assertIs(masks["peak"], prior)
