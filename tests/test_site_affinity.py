import unittest

import numpy as np
import torch

from normal_parts.site_affinity import Affinity, fit, pairs, rank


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
