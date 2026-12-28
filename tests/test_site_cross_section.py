import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_cross_section import Section, draw, features, usable


def example():
    return np.full((100, 9, 3), [180, 110, 80], dtype="B")


class SectionTest(unittest.TestCase):
    def test_features_use_sides(self):
        image = example()
        image[42:60, 4] = 110
        x, y = features(image)
        np.testing.assert_array_equal(x[50, 2], [100, 100, 100])
        self.assertEqual(y[50, 2], 0)
        self.assertFalse(usable(image[:30]))

    def test_trace_bending_strip_and_clip(self):
        obs = example()
        obs[40:56, 4] = 120
        path = np.arange(100) // 10 + 3
        field = np.zeros((100, 5))
        field[49, 2] = 1.5
        pred = np.zeros((30, 130), bool)
        draw(pred, 12, path, obs, field)
        self.assertTrue(pred[7, 61])
        self.assertTrue(pred[8, 65])
        self.assertFalse(pred[7, 65])
        self.assertEqual(pred.sum(), 18)

    @patch("normal_parts.site_cross_section.follow")
    def test_calibration_prior_and_axis(self, follow):
        rng = np.random.default_rng(16)
        rows = [
            example() + rng.integers(0, 5, example().shape, dtype="B")
            for _ in range(10)
        ]
        before = torch.get_rng_state()
        bridge = SimpleNamespace(axis=0)
        model = Section.fit(bridge, rows[:8], rows[8:], 42)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        prior = np.zeros((20, 120), bool)
        path = np.full(100, 10.0)
        for obs in rows:
            follow.return_value = (10, path, obs)
            self.assertFalse(any(m.any() for m in model.options(None, prior)))
        obs = example()
        obs[38:54, 4] = 110
        follow.return_value = (10, path, obs)
        marked = model.options(None, prior)[-1]
        self.assertTrue(marked.any())
        bridge.axis = 1
        np.testing.assert_array_equal(model.options(None, prior.T)[-1], marked.T)
        self.assertTrue(all(m is marked for m in model.options(None, marked)))

    def test_ineligible(self):
        self.assertIsNone(Section.learn(None, [], [], 42))
