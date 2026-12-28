import unittest

import numpy as np
import torch

from normal_parts.site_affinity import Affinity, fit, ownership, pairs, rank


class AffinityTests(unittest.TestCase):
    def setUp(self):
        self.p = np.zeros((80, 120), "f")
        self.p[40, 30] = 1
        self.p[40, 80] = 0.25
        self.c = np.full(self.p.shape, 120, "f")
        self.centers = np.array([[40, 55], [40, 30]])

    def test_common_center(self):
        edges, x, raw = pairs(self.c, self.p, self.centers)
        self.assertEqual(len(edges), 1)
        np.testing.assert_array_equal(x[0], [50, 120, 120, 25, 0.5])
        self.assertEqual(raw[0], 60)
        self.c[:, 50:60] = 10
        self.assertEqual(pairs(self.c, self.p, self.centers)[1][0, 1], 10)

    def test_no_center_or_no_marks(self):
        for p, centers in [(self.p, []), (self.p * 0, self.centers)]:
            row = pairs(self.c, p, centers)
            self.assertEqual(rank(None, row), [(0, None)] * 2)
            self.assertIsNone(fit([row[1]], 42, 10))

    def test_prior_preserved(self):
        self.assertIsNone(Affinity.learn(None, None, [], [], 7))
        a = Affinity(None, None, None, None)
        masks = a.options(None, self.p)
        self.assertEqual(len(masks), len(Affinity.names))
        self.assertTrue(all(m is self.p for m in masks))

    def test_weak_peak_and_affinity(self):
        net = torch.nn.Linear(4, 1)
        with torch.no_grad():
            net.weight.zero_()
            net.bias.zero_()
        row = pairs(self.c, self.p, self.centers)
        raw, neural = rank((net, torch.zeros(4), torch.ones(4)), row)
        self.assertEqual(raw[0], 60)
        self.assertEqual(neural[0], 30)
        np.testing.assert_array_equal(raw[1], neural[1])
        self.assertIsNone(fit([row[1]], 42, 5))

    def test_shared_membership_follows_centers(self):
        a = np.array([[[1, 4], [1, 4]], [[1, 4], [4, 1]], [[2, 2], [2, 2]]], "f")
        soft = ownership([a])
        self.assertGreater(soft[0], soft[2])
        self.assertGreater(soft[2], soft[1])
        self.assertAlmostEqual(float(soft[2]), 0.5)
        torch.testing.assert_close(
            ownership([a], hard=True), torch.tensor([1.0, 0.0, 1.0])
        )

    def test_ownership_invariant_to_scale_and_order(self):
        a = np.array([[[2, 3], [3, 4]], [[7, 4], [3, 6]]], "f")
        torch.testing.assert_close(ownership([a]), ownership([a[:, ::-1, ::-1] * 4]))

    def test_variable_center_count_and_zero_spread(self):
        a = np.zeros((1, 2, 1), "f")
        b = np.zeros((1, 2, 2), "f")
        torch.testing.assert_close(ownership([a, b]), torch.tensor([1.0, 0.5]))
        self.assertEqual(len(ownership([])), 0)

    def test_soft_fit_independent_of_radius(self):
        bank = [np.random.default_rng(42).uniform(1, 10, (100, 5)).astype("f")]
        weights = torch.ones(100)
        self.assertIsNone(fit(bank, 7, 0))
        self.assertIsNone(fit(bank, 7, 100, torch.zeros(100)))
        a = fit(bank, 7, 0, weights)
        b = fit(bank, 7, 100, weights)
        for u, v in zip(a[0].parameters(), b[0].parameters(), strict=True):
            torch.testing.assert_close(u, v, rtol=0, atol=0)
