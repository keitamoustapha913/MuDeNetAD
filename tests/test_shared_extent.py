import unittest

import numpy as np
import torch

from normal_parts.shared_extent import predict, review, simulate


class TestExtent(unittest.TestCase):
    def test_synthetic_mask(self):
        x = torch.arange(10 * 1024, dtype=torch.float).view(10, 1024, 1)
        changed, m = simulate(x, torch.Generator().manual_seed(7))
        torch.testing.assert_close(m.bool().flatten(1), changed[:, :, 0] != x[:, :, 0])
        self.assertTrue(m[::5].bool().all())

    def test_nearest(self):
        old = np.ones((4, 4), bool)
        small = np.eye(4, dtype=bool)
        self.assertIs(review(old, small, old, "nearest"), old)
        self.assertIs(review(old, small, small, "nearest"), small)
        self.assertIs(review(old, ~old, small), old)

    def test_no_batch_context(self):
        net = torch.nn.Conv2d(3, 1, 1)
        fields = torch.randn(26, 5, 32, 32)
        torch.testing.assert_close(predict(net, fields)[0], predict(net, fields[:1])[0])

    def test_contract(self):
        old = np.ones((5, 5), bool)
        medium = np.eye(5, dtype=bool)
        tiny = medium.copy()
        tiny[0] = False
        self.assertIs(review(old, medium, tiny), tiny)
        self.assertIs(review(old, medium, ~medium), old)
        self.assertIs(review(old, medium, ~old), medium)

    def test_saved_replay(self):
        from normal_parts.shared_extent_report import load, replay, report, summary

        for seed, expected in [
            (42, [55.839, 32.178, 15.672, 47.043, 297, 42]),
            (7, [53.396, 33.559, 15.119, 46.663, 310, 52]),
        ]:
            dataset = load(seed)
            records = replay(*dataset, "contract")
            self.assertEqual(sum(map(len, records.values())), 1568)
            self.assertEqual(summary(report(records)["all"]), expected)
