import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.site_region_exchange import Exchange, fit, pair_features
from normal_parts.site_region_local import PatchBank


class RegionExchangeTests(unittest.TestCase):
    def test_pair_features_reverse_both_sides_and_codes(self):
        left = np.array([[True, False]])
        probs = np.array([[[[0.1, 0.2, 0.7], [0.6, 0.1, 0.3]]]])
        features = pair_features(
            probs, [(left, 2), (~left, 0)], np.array([[0, 1], [1, 0]])
        )
        np.testing.assert_allclose(
            features, [[[0.7, 0.1, 0.6, 0.3], [0.6, 0.3, 0.7, 0.1]]]
        )

    def test_decline_identical_materials(self):
        m = SimpleNamespace(parts=[(None, 3), (None, 3)])
        self.assertIsNone(Exchange.learn(m, None, 42))

    def test_simulated_two_way_mixing_vs_one_way_and_absence(self):
        state = torch.get_rng_state()
        net = fit(np.array([[[1, 0, 1, 0]]], dtype="f"), 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        x = torch.tensor(
            [
                [0.6, 0.4, 0.4, 0.6],
                [1.0, 0.0, 0.4, 0.6],
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, 0.0],
            ]
        )
        self.assertEqual((net(x).flatten() > 0).tolist(), [True, False, False, False])

    def test_local_patch_does_not_replace_larger_warning(self):
        m = np.zeros((8, 8), bool)
        m[:4] = True
        t = np.zeros((4, 8, 8, 6), "f")
        bank = PatchBank.learn(m, t, t)
        self.assertIsNone(bank.refine(t[0], m))
        x = t[0].copy()
        x[2, 3] = 1
        self.assertIsNone(bank.refine(x, np.ones_like(m)))
        support, local = bank.refine(x, m)
        np.testing.assert_array_equal(support, m)
        self.assertTrue(local[2, 3])
        self.assertEqual(local.sum(), 1)
        x[:4] = 1
        self.assertIsNone(bank.refine(x, m))
