import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.site_quorum import (
    Combiner,
    combine,
    examples,
    features,
    fit_net,
    limit,
)


class QuorumTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).standard_normal((4, 3, 48, 48)).astype("f")

    def test_exchangeable(self):
        a = features(self.x[:, 0])
        self.assertEqual(a.shape, (48, 48, 9))
        np.testing.assert_array_equal(a, features(self.x[::-1, 0]))

    def test_agreement_changes_features_at_fixed_mean(self):
        a = np.zeros_like(self.x[:, 0])
        b = a.copy()
        b[0] = -1
        b[-1] = 1
        np.testing.assert_array_equal(a.mean(0), b.mean(0))
        self.assertFalse(np.array_equal(features(a), features(b)))

    def test_calibration(self):
        a = np.ones((2, 2, 2), "f")
        a[1] *= 10
        self.assertEqual(limit(a, a[:1], a[:1] * 2, np.array([True, False])), 8)
        self.assertEqual(limit(a, a[:1], a[:1] * 2, np.array([True, True])), 40)

    def test_fit_preserves_rng_and_scores_are_symmetric(self):
        state = torch.random.get_rng_state()
        data = examples(self.x, self.x + 3, np.ones((3, 48, 48), "f"))
        net = fit_net(data, 42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        a = combine(self.x, net)
        self.assertEqual(a.shape, (3, 48, 48))
        np.testing.assert_array_equal(a, combine(self.x[::-1], net))

    def test_reject_outside_locations(self):
        model = Combiner(
            SimpleNamespace(radius=64),
            [],
            SimpleNamespace(accepts=lambda p: np.zeros(len(p), bool)),
            {"mean": None},
            {"mean": 0},
        )
        self.assertFalse(model.predict(np.ones((4, 3)), self.x, (160, 160)))

    def test_round_mask_is_local_and_reproducible(self):
        from normal_parts.site_quorum import round_overlay

        c = np.zeros((96, 96, 3), "B")
        one = round_overlay(c, np.random.default_rng(42))
        two = round_overlay(c, np.random.default_rng(42))
        np.testing.assert_array_equal(one[0], two[0])
        self.assertGreater(one[1].sum(), 0)
        self.assertLess(one[1].sum(), one[1].size)

    def test_warning_requires_peak_and_mass(self):
        class Constant(torch.nn.Module):
            def __init__(self, value):
                super().__init__()
                self.value = value

            def forward(self, x):
                return torch.full_like(x[..., :1], self.value)

        points = np.array([[80, 80, 2], [0, 0, -1]])
        model = Combiner(
            SimpleNamespace(radius=64),
            [],
            SimpleNamespace(accepts=lambda p: np.ones(len(p), bool)),
            {"mixed42": Constant(4)},
            {"mixed42": 0},
        )
        fields = np.ones((4, 1, 48, 48), "f")
        out = model.predict(points, fields, (160, 160))
        self.assertIn("mixed42", out)
        self.assertNotIn("review42", out)
        model.mergers["mixed42"] = Constant(5)
        self.assertIn("review42", model.predict(points, fields, (160, 160)))
        model.thresholds["mixed42"] = 1e6
        self.assertFalse(model.predict(points, fields, (160, 160)))

    def test_peak_calibration_uses_only_active_overlays(self):
        from normal_parts.site_quorum import peak_limit

        a = np.zeros((3, 48, 48), "f")
        a[1, 2, 2] = 5
        a[2, 2, 2] = 15
        self.assertAlmostEqual(peak_limit(a, 3.0), 5.5)
        self.assertTrue(np.isinf(peak_limit(a, 16.0)))
