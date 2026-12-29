import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_item_density as density


class ItemDensityTests(unittest.TestCase):
    def test_features_use_all_but_spare_candidate(self):
        image = np.full((120, 120, 3), 90, "B")
        pts = np.array([[45, 45, 1], [80, 80, -1]])
        bank = density.samples(image, pts, 32)
        self.assertEqual(bank.shape, (1, density.SUPPORT.sum(), 18))
        np.testing.assert_allclose(bank[..., 0], 90)
        np.testing.assert_allclose(bank[..., 1:], 0)

    def test_identity_couplings_leave_gaussian_cost(self):
        model = density.Flow()
        for p in model.parameters():
            torch.nn.init.zeros_(p)
        x = torch.randn(5, 18)
        torch.testing.assert_close(model(x), x.square().sum(-1) / 2)

    def test_full_scoring_excludes_inactive_and_outer_patches(self):
        bank = (
            np.random.default_rng(42)
            .standard_normal((2, 2, density.SUPPORT.sum(), 18))
            .astype("f")
        )
        active = np.array([[True, False]])
        train = density.fit
        with patch.object(density, "fit", lambda x, s: train(x, s, steps=2)):
            scores = density.fields(bank, bank[:1] + 1, active, 42)
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(scores[0, 0].any())
        self.assertFalse(scores[0, 1].any())
        self.assertFalse(scores[:, :, ~density.INTERIOR].any())

    def test_joint_uses_validation_only_and_requires_both_scores_at_same_location(self):
        scores = np.array([[4, 8], [8, 2], [2, 16], [8, 16]], dtype="f").reshape(
            4, 1, 1, 1, 2
        )
        out = density.calibrated(scores, 1)
        np.testing.assert_allclose(out[:, 0, 0, 0, 2], [1, 0.25, 0.5, 2])

    def test_outline_keeps_peak_component_and_projects_to_image(self):
        scores = np.zeros((1, 26, 26), "f")
        scores[0, 13, 13] = 4
        scores[0, 7, 7] = 3
        args = (np.array([[90, 100, 1]]), 64, (200, 220))
        self.assertIsNone(density.outline(scores, 4, *args))
        mask = density.outline(scores, 3, *args)
        self.assertTrue(mask[102, 92])
        self.assertFalse(mask[72, 62])

    def test_abstain_without_learned_items(self):
        rows = [(True, False, 4, 0, 0)]
        result = density.extend(None, {7: {"gap_reflection": rows}}, {})
        for method in density.METHODS:
            self.assertEqual(result[7][method], rows)

    def test_memory_outline_stays_at_the_joint_peak(self):
        scores = np.zeros((1, 26, 26), "f")
        scores[0, 13, 13] = 4
        memory = np.zeros_like(scores)
        memory[0, 12:15, 12:15] = 2
        memory[0, 7, 7] = 8
        mask = density.outline(
            scores, 3, np.array([[90, 100, 1]]), 64, (200, 220), contour=memory
        )
        self.assertTrue(mask[107, 97])
        self.assertFalse(mask[72, 62])
