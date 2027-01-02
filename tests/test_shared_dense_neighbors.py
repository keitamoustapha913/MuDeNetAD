import unittest

import numpy as np
import torch

from normal_parts.shared_dense_neighbors import nearest, search


class PatchMatchTests(unittest.TestCase):
    def test_exact_distances_at_edges_and_interior(self):
        rng = np.random.default_rng(42)
        train = torch.from_numpy(rng.standard_normal((3, 4, 5, 3)).astype("f"))
        query = torch.from_numpy(rng.standard_normal((3, 4, 2, 3)).astype("f"))
        fixed, local = nearest(train, query)
        for i, j in np.ndindex(3, 4):
            region = train[max(i - 1, 0) : i + 2, max(j - 1, 0) : j + 2].reshape(-1, 3)
            for bank, actual in [(region, local), (train[i, j], fixed)]:
                expected = torch.cdist(query[i, j], bank).amin(1)
                torch.testing.assert_close(actual[i, j], expected, atol=2e-6, rtol=1e-5)

    def test_leave_out_whole_photo_including_shifted_sites(self):
        train = torch.tensor([[[[0.0], [8.0]], [[0.0], [5.0]], [[0.0], [1.0]]]])
        fixed, local = nearest(train, train, True)
        self.assertEqual(fixed[0, 0, 0], 8)
        self.assertEqual(local[0, 0, 0], 5)
        self.assertEqual(local[0, 2, 0], 1)

    def test_familiar_shift_and_unseen_patch(self):
        bank = torch.tensor([[[[1.0]], [[0.0]], [[0.0]]]])
        query = torch.tensor([[[[0.0]], [[1.0]], [[3.0]]]])
        fixed, local = nearest(bank, query)
        self.assertEqual(fixed[0, 1, 0], 1)
        self.assertEqual(local[0, 1, 0], 0)
        self.assertEqual(local[0, 2, 0], 3)

    def test_constant_bank_and_independent_query_batches(self):
        zero = np.zeros((4, 4, 3), "f")
        changed = zero + 1
        results = list(search([zero] * 3 + [changed] + [zero] * 48 + [changed], 3))
        self.assertEqual(len(results), 50)
        for first, last in zip(results[0], results[-1], strict=True):
            self.assertTrue(np.isfinite(first).all())
            np.testing.assert_array_equal(first, last)
        self.assertFalse(results[1][-1].any())


class ReadoutTests(unittest.TestCase):
    def test_linear_color_recovery_with_redundant_features(self):
        from normal_parts.shared_dense_readout import fit

        rng = np.random.default_rng(42)
        x = rng.normal(size=(4, 6, 6, 3)).astype("f")
        y = x * 0.8 + 0.17
        features = np.concatenate([x, x], axis=-1)
        w, b = fit(zip(y[:3], features[:3], strict=True))
        np.testing.assert_allclose(features[3] @ w + b, y[3], atol=5e-5)

    def test_constant_features_recover_mean(self):
        from normal_parts.shared_dense_readout import fit

        x = np.ones((4, 4, 16), "f")
        y = x[:, :, :3]
        w, b = fit([(y, x), (-y, x)])
        np.testing.assert_allclose(x @ w + b, 0)
