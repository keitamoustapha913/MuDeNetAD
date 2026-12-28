import unittest

import numpy as np
import torch

from normal_parts.site_agreement import Agreement
from normal_parts.site_attention import Profile, differences, fit, select
from normal_parts.site_withhold import complement


class AttentionTests(unittest.TestCase):
    def test_triples_are_distinct(self):
        bank = np.eye(5, dtype="f")[:, None, None, :]
        np.testing.assert_array_equal(differences(bank, bank, 42), 0)
        with self.assertRaises(ValueError):
            differences(bank, bank[:2], 42)

    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.bank = self.rng.normal(size=(38, 4, 5, 3)).astype("f")
        self.model = Agreement(self.bank)
        self.profile = Profile.learn(self.model)

    def test_no_self_reference(self):
        p = self.profile
        d = self.model.distances(self.bank[0])
        for radius in (0, 1):
            w = p.weights(radius=radius)
            np.testing.assert_array_equal(w[p.mask(radius).numpy()], 0)
            np.testing.assert_allclose((w * p.scale).sum(1), 1, atol=1e-6)
            ids = select(d, w)
            changed = d.copy()
            changed[0, 0] += 100
            np.testing.assert_array_equal(select(changed, w)[0, 0], ids[0, 0])

    def test_learned_attention_follows_data_permutation(self):
        p = self.profile
        val = self.rng.normal(size=(12, 4, 5, 3)).astype("f")
        gram = p.gram(self.model, val)
        nets = [fit([(p, gram)], 7, steps=6) for _ in range(2)]
        np.testing.assert_array_equal(p.weights(nets[0]), p.weights(nets[1]))
        perm = self.rng.permutation(20)
        new = Profile.learn(
            Agreement(self.bank.reshape(38, 20, 3)[:, perm].reshape(self.bank.shape))
        )
        np.testing.assert_allclose(
            new.weights(nets[0]), p.weights(nets[0])[perm][:, perm], atol=1e-5
        )

    def test_flat_channels(self):
        p = Profile.learn(Agreement(np.zeros_like(self.bank)))
        self.assertTrue(np.isfinite(p.weights()).all())

    def test_strong_links_excluded_even_when_far_away(self):
        a = np.full((10, 10), 1 / 9)
        np.fill_diagonal(a, 0)
        a[0] = 0
        a[0, 9] = 1
        w = complement(a)
        np.testing.assert_array_equal(w[0], [0, 1, 1, 1, 1, 1, 1, 1, 1, 0])
        np.testing.assert_array_equal(w[1], [1, 0, 1, 1, 1, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(w.diagonal(), 0)

    def test_prediction_objective_matches_direct_error(self):
        z = torch.randn(100, 20)
        gram = z.T @ z / len(z)
        w = torch.from_numpy(self.profile.weights() * self.profile.scale)
        estimate = ((w @ gram - 2 * gram) * w).sum(1).mean() + gram.diag().mean()
        torch.testing.assert_close(estimate, ((z @ w.T - z) ** 2).mean())
