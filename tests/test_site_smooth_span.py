import unittest

import numpy as np
import torch

from normal_parts.site_smooth_span import SmoothSpan, fit, gradients, scores, select


class SmoothSpanTest(unittest.TestCase):
    def test_constant_along_axis_has_only_transverse_gradients(self):
        patches = torch.arange(33.0).view(1, 33, 1).expand(1, 33, 81)
        self.assertEqual(gradients(patches).tolist(), [[1, 0]])
        self.assertEqual(scores(None, patches.numpy()).tolist(), [1])

    def test_choose_overlap_before_strength(self):
        prior = np.zeros((80, 100), bool)
        prior[38:42, 20:80] = True
        rows = np.array([[40, 8, 50, 40, 0, 0], [64, 12, 50, 40, 0, 0]], float)
        result = select(prior, rows, np.array([20.0, 10.0]), 5)
        self.assertTrue(result[40, 19])
        self.assertFalse(result[40, 15])
        self.assertFalse(prior[40, 19])

    def test_does_not_replace_a_large_or_unrelated_warning(self):
        rows = np.array([[24, 8, 50, 40, 0, 0]], float)
        large = np.ones((80, 100), bool)
        small = np.zeros_like(large)
        small[:10] = True
        for prior in (large, small):
            self.assertIs(select(prior, rows, np.array([10.0]), 5), prior)

    def test_validation_tie_and_empty_prior(self):
        prior = np.eye(10, dtype=bool)
        rows = np.array([[12, 12, 5, 5, 0, 0]], float)
        self.assertIs(select(prior, rows, np.array([5.0]), 5), prior)
        empty = np.zeros_like(prior)
        model = SmoothSpan(1, empty, None, 5)
        self.assertIs(model.predict(None, empty), empty)
        self.assertIsNone(SmoothSpan.learn(None, [], [], 42, "learned"))

    def test_training_keeps_random_state_and_learns_smoothing(self):
        data = np.random.default_rng(42).integers(0, 256, (32, 33, 81), dtype="B")
        state = torch.random.get_rng_state()
        model = fit(data, 42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        changed = 0.1 * data + 0.9 * data.mean(2, keepdims=True)
        self.assertGreater(scores(model, changed).mean(), scores(model, data).mean())
