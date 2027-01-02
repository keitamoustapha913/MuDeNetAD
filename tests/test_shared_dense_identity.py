import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts.shared_dense_identity import context, distances, fit, grid, select
from normal_parts.shared_dense_prior import distributions, fields, priors


class HiddenCenterTests(unittest.TestCase):
    def test_center_invisible_even_at_corner(self):
        for row, col in ((0, 0), (4, 5), (8, 9)):
            x = np.zeros((72, 80, 3), "B")
            first = context(grid(x))
            x[8 * row : 8 * row + 8, 8 * col : 8 * col + 8] = 255
            last = context(grid(x))
            np.testing.assert_array_equal(first[row, col], last[row, col])
            self.assertTrue(np.any(first != last))
            self.assertEqual(last.shape, (9, 10, 48))

    def test_retrieval_cannot_choose_using_observed_center(self):
        bank = torch.tensor([[[0.0], [8.0], [9.0]]])
        reference = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]])
        queries = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
        observed = torch.tensor([[[0.0], [8.0]]])
        result = select(bank, reference, queries, observed, k=1)
        torch.testing.assert_close(result, torch.tensor([[0.0, 8.0]]))

    def test_site_frequencies_and_smoothing(self):
        x = np.zeros((4, 1, 2, 3), "f")
        x[:, :, 1] = 1
        centers = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        base, local = priors(x, centers)
        self.assertTrue((local > 0).all())
        self.assertEqual(base[0], base[1])
        self.assertGreater(local[0, 1, 1], local[0, 0, 1])
        probs = distributions(base, local, torch.full((3, 1, 2, 3), 1 / 3))
        for p in probs.values():
            torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))

    def test_same_context_score_across_reports_and_batches(self):
        rng = np.random.default_rng(42)
        train = rng.uniform(-1, 1, (9, 8, 7, 3)).astype("f")
        photos = list(rng.uniform(-1, 1, (13, 8, 7, 3)).astype("f"))
        state = fit(train, 7, steps=2)
        baseline = np.stack(list(distances(state, train, photos)))
        scores, error = fields(state, train, photos, 2)
        np.testing.assert_allclose(
            scores["context"], [cv.blur(x[..., 4], (3, 3)) for x in baseline], rtol=1e-5
        )
        _, alone = fields(state, train, photos[:2], 2)
        for k, v in error.items():
            self.assertAlmostEqual(v, alone[k], places=4)


class RegionAttentionTests(unittest.TestCase):
    def test_irregular_grid_covered_once(self):
        from normal_parts.shared_dense_attention import regions

        for side in (2, 4, 8):
            coverage = np.zeros((47, 80), "i")
            for area in regions(*coverage.shape, side):
                coverage[area] += 1
            np.testing.assert_array_equal(coverage, np.ones_like(coverage))

    def test_no_self_match_or_hidden_region_input(self):
        from normal_parts.shared_dense_attention import attend

        diff = torch.rand(4, 8, 8)
        weight = torch.ones(4, 4)
        scores = attend(diff, weight, True)
        self.assertFalse(scores.diagonal(dim1=1, dim2=2).any())
        torch.testing.assert_close(scores.sum(-1), torch.ones(4, 8))
        diff[1] *= 100
        newer = attend(diff, weight, True)
        torch.testing.assert_close(scores[1], newer[1])
        self.assertFalse(torch.equal(scores[0], newer[0]))

    def test_learn_corresponding_region(self):
        from normal_parts.shared_dense_attention import learn

        x = torch.arange(32)
        ids = torch.stack([x % 2, x % 2, (x // 2) % 2, (x // 4) % 2])
        weights = learn(torch.nn.functional.one_hot(ids, 2).float(), steps=40)
        self.assertGreater(weights[0, 1], weights[0, 2:].max())
        self.assertFalse(weights.diagonal().any())
