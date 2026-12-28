import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.site_step import Step, fit, peak, windows


def sample(jump=0):
    y = np.full(100, 30.0)
    y[50:] += jump
    return 10, 8, np.stack((y, np.full_like(y, 8)))


class TestStep(unittest.TestCase):
    def test_difference_localizes_edge(self):
        score, x, y = peak(sample(4), None)
        self.assertEqual((score, x, y), (0.5, 59, 31))

    def test_reject_empty_paths(self):
        t = sample()
        t[2][1] = 0
        self.assertEqual(len(windows(t)[0]), 0)
        self.assertEqual(peak(t, None), (0, 0, 0))
        self.assertIsNone(Step.learn(None, [], [], 42))

    def test_prior_is_protected(self):
        prior = np.ones((20, 30), bool)
        s = Step(None, None, (0, 0))
        self.assertTrue(all(a is prior for a in s.options(None, prior)))

    def test_fit_and_transpose(self):
        model = fit([sample()], 42)
        score, x, _ = peak(sample(5), model)
        self.assertGreater(score, 0.3)
        self.assertLessEqual(abs(x - 60), 3)
        b = SimpleNamespace(orient=lambda a: a.T)
        s = Step(b, model, (0.3, 0.3))
        prior = np.zeros((120, 70), bool)
        self.assertFalse(any(a.any() for a in s.predict(sample(), prior)))
        for a in s.predict(sample(5), prior):
            self.assertEqual(a.shape, prior.shape)
            self.assertTrue(a[60, 32])
