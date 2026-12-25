import unittest

import numpy as np

from normal_parts.context_boundary import crossing, profile, strongest


class TestContextBoundary(unittest.TestCase):
    def test_change_in_variability(self):
        means = np.zeros((3, 200, 3))
        means[:, 60:, :] = np.arange(3)[:, None, None] * 20
        means[:, 135:, :] *= 4
        self.assertEqual(strongest(means, np.array([135, 160]), 16), 60)
        self.assertIsNone(strongest(means * 0, np.array([135, 160]), 16))

    def test_axis_permutation(self):
        image = np.arange(100 * 50 * 3).reshape(100, 50, 3)
        points = np.array([[19, 53], [21, 66]])
        a, u = profile(image, points, 1, 12)
        b, v = profile(image.transpose(1, 0, 2), points[:, ::-1], 0, 12)
        self.assertEqual(u, v)
        np.testing.assert_array_equal(a, b)

    def test_cut_with_outlier(self):
        a, b = np.array([50, 10, 180]), np.array([10, 120, 100])
        x = np.stack([a] * 14 + [b] * 34)
        x[5] = b
        self.assertEqual(crossing(x, a, b), 14)
        self.assertEqual(crossing(x[::-1], b, a), 34)
