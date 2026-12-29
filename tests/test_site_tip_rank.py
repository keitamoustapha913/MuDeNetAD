import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.site_bare_ends import outline
from normal_parts.site_tip_rank import TipRank, crop, features, fit, project


class TipRankTest(unittest.TestCase):
    def setUp(self):
        self.pair = np.array([[45.0, 60.0], [125.0, 60.0]])
        self.span = SimpleNamespace(
            limits=(np.array([57, 85]),),
            dense=(None, None, None, 19.0, [np.zeros((49, 106))]),
        )
        self.prior = outline((120, 180), self.pair, 19, 29)
        self.image = np.zeros((120, 180, 3), "B")
        self.image[55:65, 45:126] = 140
        self.bare = Mock(limit=1, width=29)
        self.bare.match.return_value = (2, self.pair)

    def test_native_sampling_is_equivariant_to_endpoint_order(self):
        a, b = crop(self.image, np.stack([self.pair, self.pair[::-1]]))
        np.testing.assert_array_equal(a, b[::-1])
        self.assertEqual(features(a).shape, (2, 2, 3))
        self.assertTrue(np.isfinite(features(np.zeros_like(a))).all())

    def test_project_only_missing_length_beyond_weaker_end(self):
        model = TipRank(Mock(return_value=torch.tensor([[3.0], [-1.0]]).repeat(25, 1)))
        mask = model.predict(self.bare, self.span, self.image, self.prior)
        self.assertTrue(mask[60, 150])
        self.assertFalse(mask[60, 160])
        self.assertFalse(mask[60, 40])
        np.testing.assert_array_equal(
            mask, project(self.pair[::-1], self.span, 0, self.prior)
        )

    def test_abstain_on_tie_or_revised_mask(self):
        net = Mock(return_value=torch.ones(50, 1))
        model = TipRank(net)
        self.assertIs(
            model.predict(self.bare, self.span, self.image, self.prior), self.prior
        )
        revised = np.roll(self.prior, 1, axis=0)
        self.assertIs(model.predict(self.bare, self.span, self.image, revised), revised)
        net.assert_called_once()

    def test_reproducible_ranking_without_global_seed_changes(self):
        x = np.ones((20, 2, 3), "f")
        x[:, 0] *= 2
        state = torch.random.get_rng_state()
        a = fit(x, 42, steps=10)
        b = fit(x, 42, steps=10)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        y = a(torch.from_numpy(np.log(x)))
        self.assertTrue((y[:, 0] > y[:, 1]).all())
        self.assertTrue(torch.equal(y, b(torch.from_numpy(np.log(x)))))
