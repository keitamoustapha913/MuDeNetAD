import unittest

import numpy as np
import torch

from normal_parts import site_exchange_extent as exchange
from normal_parts.site_span_edit import scores


class ExchangeTests(unittest.TestCase):
    def test_only_copied_pairs_get_both_possible_extents(self):
        pairs = torch.tensor([[20.0, 40.0]])
        x, y = exchange.simulate(pairs, torch.arange(60) + 0.5, 30)
        self.assertTrue(torch.all(x[::3, 0] == x[::3, 1]))
        self.assertTrue(torch.all(y[::3, 20:40] == 1))
        self.assertEqual(y.sum(), 200)
        self.assertTrue(torch.all(x[1::3].min(1).values < 20))
        self.assertTrue(torch.all(x[2::3] == pairs))

    def test_permutation_and_length_context(self):
        state = torch.get_rng_state()
        model = exchange.fit([[20, 40], [41, 19], [21, 39]], 60, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        pairs = np.array([[19, 21], [40, 41], [20, 40], [12, 40]])
        masks = scores(model, pairs)
        np.testing.assert_allclose(
            masks, scores(model, pairs[:, ::-1].copy())[:, ::-1], atol=1e-5
        )
        self.assertTrue((masks[:2, :, 30] > 0.5).all())
        self.assertTrue((masks[2:, :, 30] < 0.5).all())
        self.assertEqual(exchange.probe(model, [[20, 40], [41, 19]]), (0, 2, 2))

    def test_no_inventory_preserves_prior(self):
        row = (False, True, 100, 100, 90)
        result = exchange.extend(None, {42: {"joint_completion": [row]}}, {}, {})
        for key in exchange.METHODS:
            self.assertEqual(result[42][key], [row])
