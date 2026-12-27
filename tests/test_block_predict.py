import unittest

import numpy as np

from normal_parts.block_predict import groups, predict, signals


class GroupTest(unittest.TestCase):
    def test_inverted_variation(self):
        x = np.random.default_rng(1).normal(size=(100, 4, 2))
        x -= x.mean(0)
        x[:, 2:] = -x[:, :2]
        for balanced in (False, True):
            labels = groups(x, 2, balanced)
            np.testing.assert_array_equal(labels[:2], labels[2:])
            self.assertNotEqual(labels[0], labels[1])

    def test_mask_is_excluded(self):
        rng = np.random.default_rng(7)
        ref = rng.normal(size=(28, 6, 2))
        query = rng.normal(size=(4, 6, 2))
        labels = np.array([0, 1, 0, 1, 0, 1])
        a = predict(ref, query, labels)
        query[:, ::2] += 10
        b = predict(ref, query, labels)
        np.testing.assert_allclose(a[:, ::2], b[:, ::2], atol=1e-10)
        self.assertGreater(abs(a[:, 1::2] - b[:, 1::2]).max(), 0.1)

    def test_normal_scaling(self):
        rng = np.random.default_rng(7)
        ref = rng.normal(size=(32, 8, 8, 3))
        q = rng.normal(size=(67, 8, 8, 3))
        x, labels = signals(ref, q, True)
        np.testing.assert_array_equal(np.bincount(labels), [16] * 4)
        q[-1] *= 18
        y, _ = signals(ref, q, True)
        np.testing.assert_allclose(x[:-1], y[:-1])
        self.assertGreater(y[-1].mean(), x[-1].mean())
