import itertools
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts import site_crop_identity as identity


class IdentityTest(unittest.TestCase):
    def test_duplicates_cannot_reuse_one_reference(self):
        bank = np.eye(2)[None]
        query = bank[:, [0, 0]]
        scores = identity.distances(bank, query)[0]
        self.assertEqual(scores[:2].sum(), 0)
        self.assertEqual(scores[2].sum(), 1)
        self.assertEqual(identity.distances(bank, bank[:, ::-1]).sum(), 0)

    def test_ceiling_matches_exhaustive_subsets(self):
        rng = np.random.default_rng(42)
        for _ in range(20):
            grid = rng.integers(0, 6, (8, 9))
            target = rng.random(grid.shape) < 0.3
            best = 0
            for selection in itertools.product((False, True), repeat=5):
                pred = np.array((False, *selection))[grid]
                best = max(
                    best, 2 * (pred & target).sum() / (pred.sum() + target.sum())
                )
            self.assertAlmostEqual(identity.best_outline(grid, target), best)

    def test_failed_proposals_contribute_zero(self):
        group = SimpleNamespace(count=2)
        target = np.ones((4, 4), bool)
        collection = group, None, None, ([[], [1, 2]], [None, np.ones((4, 4), "B")])
        np.testing.assert_array_equal(
            identity.ceiling(collection, [target, target]), [0, 1]
        )

    def test_crops_are_centered_and_exclude_other_regions(self):
        labels = np.zeros((18, 20), int)
        labels[1:9, 1:7] = 2
        labels[9:17, 14:20] = 5
        small = np.full((18, 20, 3), 255, "B")
        group = SimpleNamespace(regions=lambda _: (small, labels, np.array([2, 5])))
        tiles, indices = identity.parts(group, None)
        np.testing.assert_array_equal(tiles[0], tiles[1])
        np.testing.assert_array_equal(indices == 1, labels == 2)
        np.testing.assert_array_equal(indices == 2, labels == 5)
        np.testing.assert_array_equal(tiles[..., 0], tiles[..., 3])

    def test_encoder_repeats_and_preserves_rng(self):
        crops = np.random.default_rng(12).integers(0, 256, (5, 24, 24, 4), dtype="B")
        before = torch.random.get_rng_state()
        a, b = [identity.train_encoder([[crops]], 42, steps=2) for _ in range(2)]
        torch.testing.assert_close(before, torch.random.get_rng_state())
        np.testing.assert_array_equal(
            identity.embed(crops, a), identity.embed(crops, b)
        )
