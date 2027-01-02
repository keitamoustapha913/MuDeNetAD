import unittest

import numpy as np
import torch

from normal_parts.shared_dense_attention import describe
from normal_parts.shared_dense_balance import amounts
from normal_parts.shared_dense_exposure import sensitivity
from normal_parts.shared_dense_identity import palette
from normal_parts.shared_dense_light import offsets
from normal_parts.shared_dense_regions import indices
from normal_parts.shared_dense_tones import kernel, maps, width


class ToneTests(unittest.TestCase):
    def test_similar_centers_share_evidence_and_preserve_mass(self):
        centers = torch.tensor([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.9, 0.0, 0.0]])
        torch.testing.assert_close(kernel(centers, 0), torch.eye(3))
        mix = kernel(centers, width(centers))
        torch.testing.assert_close(mix.sum(1), torch.ones(3))
        self.assertGreater(mix[0, 1], mix[0, 2])
        self.assertGreater(mix[0, 0], mix[0, 1])

    def test_constant_palette_finite(self):
        centers = torch.zeros(4, 3)
        torch.testing.assert_close(
            kernel(centers, width(centers)), torch.full((4, 4), 0.25)
        )

    def test_shift_estimate_ignores_local_change_and_other_photos(self):
        rng = np.random.default_rng(42)
        train = rng.uniform(-0.5, 0.5, (12, 10, 10, 3)).astype("f")
        train[:, :4] = 0
        query = train.mean(0, keepdims=True) + 0.03
        query[0, 0, 0] = 1
        query[0, 4:] = -0.6
        np.testing.assert_allclose(offsets(train, query), 0.03, atol=1e-6)
        np.testing.assert_array_equal(
            offsets(train, query), offsets(train, np.concatenate([query, -query]))[:1]
        )

    def test_identity_mix_matches_original_maps(self):
        rng = np.random.default_rng(11)
        train = rng.uniform(-1, 1, (12, 8, 8, 3)).astype("f")
        query = rng.uniform(-1, 1, (6, 8, 8, 3)).astype("f")
        areas = indices(np.indices((8, 8))[0] // 2)
        centers = palette(train, 7)
        bank, hist = describe(train, centers, areas=areas)
        obs, q = describe(query, centers, areas=areas)
        baseline = amounts(train, query, 7, areas)["conditional"]
        result = maps(bank, hist, obs, q, areas, torch.eye(len(centers)))
        np.testing.assert_allclose(result, baseline, atol=1e-5)
        torch.testing.assert_close(
            sensitivity(train, areas, centers, hist, 0), torch.zeros_like(hist[:, :1])
        )
