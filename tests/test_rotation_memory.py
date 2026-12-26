import unittest

import numpy as np
import torch

from normal_parts.agreement_stability import estimate
from normal_parts.rotation_memory import crop, distances, evidence
from normal_parts.rotation_results import factors


class RotationTest(unittest.TestCase):
    def test_patch_center(self):
        im = np.zeros((90, 125, 3), np.uint8)
        im[36:46, 72:82] = 255
        for angle in (0, 90, 137, 310):
            patch = crop(im, 41, 77, angle)
            self.assertEqual(patch.shape, (32, 32, 3))
            self.assertTrue((patch[15:17, 15:17] == 255).all())

    def test_neighbor_and_empty(self):
        bank = torch.eye(3)
        f = torch.tensor([[0.0, 1.0, 0.0], [0.6, 0.0, 0.8]])
        np.testing.assert_allclose(distances(f, bank), [0, 0.2], atol=1e-6)
        self.assertEqual(
            evidence(None, np.zeros((12, 8, 8), bool), None, None, None), [None] * 12
        )

    def test_neutral_and_control(self):
        groups = np.arange(12).reshape(2, 6)
        item = [[0, 1, 7, 128, 1024], [10, 4, 0, 2, 7], [1, 1, 9, 2, 7]]
        w = factors([None] * 12, 0, "favor")
        np.testing.assert_array_equal(estimate(item, groups, w), estimate(item, groups))
        rows = [[100, 30, 4, 1]] * 12
        np.testing.assert_allclose(
            factors(rows, 0, "favor") * factors(rows, 0, "control"), 1
        )
        with self.assertRaises(ValueError):
            factors([[5, 6, 0, 0]] * 12, 0, "favor")

    def test_weighted_direct_vote(self):
        from normal_parts.agreement_inspector import vote
        from normal_parts.independent_results import joint
        from normal_parts.warning_cache import score

        rng = np.random.default_rng(42)
        masks = rng.random((12, 8, 7)) < 0.4
        truth = rng.random((8, 7)) < 0.25
        w = rng.uniform(0.5, 2, 12)
        groups = np.arange(12).reshape(2, 6)
        result = estimate(joint(masks, truth), groups, w)
        for group, row in zip(groups, result, strict=True):
            self.assertEqual(score(vote(masks[group], w[group]), truth), row.tolist())
        for wrong in (np.zeros(6), np.ones(7), np.full(6, np.nan)):
            with self.assertRaises(ValueError):
                vote(masks[:6], wrong)
