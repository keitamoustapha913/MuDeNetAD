import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_center_heatmap as centers


class CenterTests(unittest.TestCase):
    def row(self, x):
        return SimpleNamespace(
            origin=np.array([x, 40.0]),
            quality=0.8,
            pixels=np.tile(np.arange(4) * 50, (31, 46)).astype("B"),
        )

    def test_learn_reference_count(self):
        pair = [self.row(12), self.row(52)]
        groups = [pair, pair[:1], pair]
        ids, pts = centers.references(groups)
        self.assertEqual(ids, [0, 2])
        self.assertEqual(np.shape(pts), (2, 2, 2))
        self.assertEqual(centers.references(groups[:2]), ([], []))
        self.assertEqual(centers.references([[], []]), ([], []))

    def test_two_distinct_centers(self):
        z = centers.heatmap([[[9.5, 13.5], [41.5, 13.5]]], (10, 15))[0]
        self.assertEqual(z[3, 2], 1)
        self.assertEqual(z[3, 10], 1)
        self.assertLess(z[3, 6], 0.1)
        self.assertEqual((z == 1).sum(), 2)

    def test_rotation_restores_rectangle(self):
        x = np.random.default_rng(42).standard_normal((3, 12, 22)).astype("f")
        actual = centers.field(x, torch.nn.Identity())
        np.testing.assert_allclose(
            actual, torch.tensor(x[0]).sigmoid().numpy(), atol=1e-6
        )

    def test_prior_is_retained_and_only_overlapping_warnings_expand(self):
        first = np.eye(5, dtype=bool)
        other = ~first
        self.assertIs(centers.combine(first, other), first)
        self.assertIs(centers.combine(first & False, other), other)
        other[0, 0] = True
        self.assertTrue(centers.combine(first, other).all())
        self.assertEqual(first.sum(), 5)

    def test_sparse_examples_leave_state_unchanged(self):
        state = torch.get_rng_state()
        self.assertIsNone(centers.train([], [], 7))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertIsNone(centers.Centers.learn(None, [], [], 42))

    @patch.object(centers.tw, "score")
    def test_calibration(self, score):
        score.side_effect = [[(1, None)], [(7, None)]]
        self.assertEqual(centers.cutoff(None, [[], []]), 7)
        self.assertAlmostEqual(centers.cutoff(None, []), np.log(99))
