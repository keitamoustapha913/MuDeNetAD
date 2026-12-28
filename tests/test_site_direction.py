import unittest

import numpy as np
import torch

from normal_parts import site_direction as d


class DirectionTest(unittest.TestCase):
    def setUp(self):
        self.v = np.zeros((3, 2, 41, 60), "B")
        self.v[:, 0, :, :26] = 240
        self.v[:, 0, :, 26:] = 160
        self.v[:, 1] = 90

    def test_head_excluded_from_comparison(self):
        w = d.width(self.v)
        self.assertEqual(w + 1, 26)  # First shaft column after the last head pixel.
        x = d.healthy(self.v, w)
        self.v[:, 0, :, :26] = 0
        np.testing.assert_array_equal(x, d.healthy(self.v, w))

    def test_reversing_endpoints_reverses_scores(self):
        net = torch.nn.Linear(6, 1, bias=False)
        net.weight.data.fill_(1)
        a = d.healthy(self.v, 26)
        z = d.rank(net, a)
        self.assertTrue((z[:, 0] > z[:, 1]).all())
        np.testing.assert_allclose(z[:, ::-1], d.rank(net, a[:, :, ::-1].copy()))

    def test_reversing_geometry_preserves_mask(self):
        m = np.zeros((100, 150), bool)
        ends = np.array([[15.0, 30.0], [100.0, 60.0]])
        a = d.project(m, ends, 0, 10, 26, 20)
        b = d.project(m, ends[::-1], 1, 10, 26, 20)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(a[30, 15])
        self.assertFalse(a[60, 100])

    def test_uninformative_pairs_disable_selection(self):
        self.assertIsNone(d.Direction.build(self.v * 0, self.v * 0, 42))

    def test_unpaired_warning_stays_unchanged(self):
        m = np.ones((40, 40), bool)
        self.assertIsNone(d.Direction.learn(None, [], [], 42))
        self.assertTrue(
            all(v is m for v in d.Direction(None, 20, 26, 0.9).options(None, m))
        )
