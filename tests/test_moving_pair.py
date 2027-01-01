import unittest

import numpy as np
import torch

from moving_pair import PairReview, complementary, conflict, fit_roles, logits
from moving_pair_report import review


class PairTests(unittest.TestCase):
    def test_symmetry(self):
        z = torch.tensor([[10.0, -9.0], [3.0, -4.0]])
        a = complementary(z)
        torch.testing.assert_close(a, complementary(-z))
        torch.testing.assert_close(a, complementary(z.flip(1)))
        self.assertLess(a, complementary(z.abs()))

    def test_separation(self):
        x = np.zeros((24, 2, 24, 64), dtype="f")
        x[:, 0, :, :20] = 1
        x[:, 1, :, 40:] = 1
        x[::2] = x[::2, ::-1].copy()
        z = logits(fit_roles(x, 42, steps=50), x)
        self.assertTrue((z[:, 0] * z[:, 1] < 0).all())

    def test_holdout(self):
        z = np.array([[2, 4], [-1, -5], [2, -3], [0, -3]])
        np.testing.assert_array_equal(conflict(z), [2, 1, 0, 0])
        v = "validation/good/a"
        t = "test/good/b"
        limit, rows = review({v: {"x": [2, [0, 0, 1]]}, t: {"x": [3, [0, 0, 2]]}}, "x")
        self.assertEqual(limit, 2)
        self.assertNotIn("calibrated", rows[v])
        self.assertIn("calibrated", rows[t])

    def test_prior(self):
        mask = np.ones((2, 2), bool)
        self.assertIs(PairReview.refine(None, None, mask), mask)

    def test_paired_archive(self):
        from moving_pair_report import records

        data = {
            name: metrics
            for name, _, mode, _, _, metrics in records()
            if mode == "calibrated"
        }
        for seed in ("42", "7"):
            self.assertEqual(data["random" + seed][0], 52)
            self.assertGreaterEqual(data["pair" + seed][0], 89)
            self.assertEqual(data["pair" + seed][2], 0)
            self.assertGreater(data["pair" + seed][4], data["random" + seed][4])
