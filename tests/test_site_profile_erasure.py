import unittest

import numpy as np
import torch

from normal_parts import site_profile_erasure as erasure


class ErasureTest(unittest.TestCase):
    def setUp(self):
        self.pair = np.array([[[[5, 6], [30, 6]], [[8, 24], [37, 24]]]], float)
        self.map = np.zeros((32, 48), "f")
        self.map[6, 5:31] = 1
        self.map[24, 8:38] = 1

    def test_paired_examples_remove_only_the_other_part(self):
        a, b = erasure.examples([self.map], self.pair, self.map.shape, 3)
        np.testing.assert_array_equal(a.sum(1), [112, 112])
        np.testing.assert_array_equal(b.sum(1), [52, 60])
        np.testing.assert_array_equal(self.map.sum(), 56)
        c, d = erasure.examples([self.map], self.pair[:, ::-1], self.map.shape, 3)
        np.testing.assert_array_equal(a, c[::-1])
        np.testing.assert_array_equal(b, d[::-1])

    def test_rotating_both_axes_preserves_features(self):
        seg = self.pair[0, 0]
        before = erasure.describe(self.map, seg, self.map.shape, 3)
        after = erasure.describe(self.map.T, seg[:, ::-1], self.map.T.shape, 3)
        np.testing.assert_array_equal(before, after)

    def test_dim_controls_preserve_relative_shape_and_total(self):
        a = np.array([[4, 2, 6], [0, 0, 0]], "f")
        b = np.array([[4, 2, 0], [0, 0, 0]], "f")
        dim = erasure.dim(a, b)
        np.testing.assert_array_equal(dim.sum(1), b.sum(1))
        np.testing.assert_array_equal(dim, a / 2)

    def test_model_reproducibility_and_rng_isolation(self):
        a, b = erasure.examples([self.map], self.pair, self.map.shape, 3)
        state = torch.random.get_rng_state()
        score, floor = erasure.train(a, b, 42)
        again, _ = erasure.train(a, b, 42)
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        np.testing.assert_array_equal(score(b), again(b))
        self.assertGreater(floor, score(erasure.dim(a, b)).max())
