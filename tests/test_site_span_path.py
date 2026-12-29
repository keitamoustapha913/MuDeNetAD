import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_span_path import SpanPath, fit, outline, profile


class SpanPathTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((36, 100), bool)
        self.mask[13:23] = True
        self.bridge = SimpleNamespace(width=10, axis=False)
        self.model = SpanPath("direct", None, 0.8, 1.2, 0.3, 0)

    def test_interpolate_center_across_missing_pixels(self):
        self.mask[:, 42:55] = False
        f, n, y = profile(self.mask, 10)
        np.testing.assert_array_equal(y, 17.5)
        np.testing.assert_array_equal(n[42:55], 0)
        region = outline(self.mask.shape, n, y, f[:, 0] < 0.8, 10)
        self.assertTrue(region[17, 43:54].all())
        self.assertFalse(region[0].any())
        self.assertFalse(region[:, 0].any())

    def test_find_jump_with_unchanged_width_in_either_orientation(self):
        self.mask[:, 50:] = np.roll(self.mask[:, 50:], 6, axis=0)
        prior = np.zeros((36, 140), bool)
        with patch("normal_parts.site_span_path.extract", return_value=(20, self.mask)):
            result = self.model.predict(self.bridge, None, prior)
            self.assertTrue(result[20, 70])
            self.assertFalse(result[:, :60].any())
            self.bridge.axis = True
            np.testing.assert_array_equal(
                self.model.predict(self.bridge, None, prior.T), result.T
            )
        self.assertIs(self.model.predict(None, None, result), result)

    def test_no_change_for_uniform_path_or_missing_supports(self):
        prior = np.zeros((36, 140), bool)
        with patch("normal_parts.site_span_path.extract", return_value=(20, self.mask)):
            self.assertFalse(self.model.predict(self.bridge, None, prior).any())
        with patch("normal_parts.site_span_path.extract", return_value=None):
            self.assertIs(self.model.predict(self.bridge, None, prior), prior)
            self.assertIsNone(SpanPath.learn(self.bridge, [None], [], 42, "both"))

    def test_repeated_training_and_rng_isolation(self):
        features = np.array([[1.0, 0.0, 0.0], [0.9, 0.05, 0.05]], "f")
        state = torch.random.get_rng_state()
        first = fit(features, 7)
        second = fit(features, 7)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        for a, b in zip(first.parameters(), second.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
