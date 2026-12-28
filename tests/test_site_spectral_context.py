import itertools
import unittest

import numpy as np
import torch

from normal_parts.site_spectral_context import Context, fit, independent


class SpectralContextTest(unittest.TestCase):
    def test_shuffle_preserves_each_joint_descriptor(self):
        x = np.arange(120).reshape(10, 2, 2, 3)
        y = independent(x)
        for i, j in itertools.product(range(2), repeat=2):
            self.assertCountEqual(map(tuple, x[:, i, j]), map(tuple, y[:, i, j]))
        self.assertFalse(np.array_equal(y[:, 0, 0, 0] + 3, y[:, 0, 1, 0]))

    def test_expected_noise_matches_all_independent_choices(self):
        bank = np.random.default_rng(4).normal(size=(5, 1, 2, 3)) * 12
        model = Context.learn(bank)
        combos = np.array(
            [
                [bank[i, 0, 0], bank[j, 0, 1]]
                for i, j in itertools.product(range(5), repeat=2)
            ]
        )
        np.testing.assert_allclose(
            model.examples(combos[:, None])[1], model.noise, atol=1e-8
        )
        np.testing.assert_allclose(model.examples(bank)[1], model.signal, atol=1e-8)

    def test_incompatible_pair_is_unusual_despite_familiar_values(self):
        images = np.tile(np.array([10.0, 70.0])[:, None, None, None], (8, 1, 2, 1))
        model = Context.learn(images)
        state = torch.get_rng_state()
        net = fit([model.examples(images)], seed=7, steps=80)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        query = images[:2].copy()
        query[1, 0, 1] = 10
        scores = model.score(query, model.gains(net))
        self.assertGreater(scores[1].mean(), scores[0].mean() * 2)
        np.testing.assert_allclose(model.score(query[:1], model.gains(net)), scores[:1])

    def test_constant_bank_and_rotation(self):
        a = np.ones((8, 3, 4, 2))
        constant = Context.learn(a)
        np.testing.assert_array_equal(constant.score(a, constant.analytic(0.25)), 0)
        x = np.random.default_rng(23).normal(size=a.shape) * 10

        def predict(train, query):
            model = Context.learn(train)
            return model.score(query, model.analytic(0.25))

        def rotate(t):
            return np.rot90(t, axes=(1, 2))

        np.testing.assert_allclose(
            rotate(predict(x, a)), predict(rotate(x), rotate(a)), atol=1e-7
        )
