import unittest

import numpy as np

from normal_parts.mobile_novelty import features, fit


class RadialNovelty(unittest.TestCase):
    def test_invariant_to_angular_origin_and_signed_difference(self):
        x = np.array([[250, 250], [10, 10], [0, 20]], dtype="B")
        np.testing.assert_allclose(features(x), [250, 10, 10, 0, 0, 10, 240, 10])
        np.testing.assert_allclose(features(x), features(x[:, ::-1]))

    def test_training_limit_excludes_self_match(self):
        train = np.zeros((6, 1, 3, 4))
        train[-1] = 50
        valid = np.ones((6, 1), bool)
        score, limit = fit(train, valid, train[:1], valid[:1])
        self.assertAlmostEqual(limit, score(train[-1:]).item() * 5 / 4)
        self.assertGreater(score(train[-1:] * 3).item(), limit)
        valid[-1] = False
        _, limit = fit(train, valid, train[:1], valid[:1])
        self.assertLess(limit, score(train[-1:]).item())

    def test_validation_can_raise_limit(self):
        x = np.zeros((6, 1, 3, 4))
        ok = np.ones((6, 1), bool)
        score, limit = fit(x, ok, x + 10, ok)
        self.assertAlmostEqual(limit, score(x + 10)[0, 0])
        self.assertGreater(limit, 0)
