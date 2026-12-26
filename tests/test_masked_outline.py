import unittest

import numpy as np
import torch

from normal_parts.masked_outline import eligible, fit_fields, stability
from normal_parts.masked_outline_results import compare


class TestMaskedOutline(unittest.TestCase):
    def test_selection(self):
        images = np.zeros((12, 64, 80, 3), np.uint8)
        self.assertFalse(eligible(stability(images)))
        images[:, 8:56, 8:72] = 160
        self.assertTrue(eligible(stability(images)))
        images[:6, :, 40:] = 0
        self.assertFalse(eligible(stability(images)))

    def test_reproducible_regression(self):
        data = np.random.default_rng(42).normal(size=(12, 8, 8)).astype("f")
        mean = data.mean(0)
        basis = np.eye(64, 3, dtype="f")
        state = torch.get_rng_state()
        a, x = fit_fields(data, mean, basis, 7, steps=4)
        b, y = fit_fields(data, mean, basis, 7, steps=4)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(x, y)
        z = torch.ones(64)
        self.assertTrue(torch.equal(a(z), b(z)))

    def test_replay(self):
        prior = {"x": [5, 1, 1]}
        limits = {
            "coverage": 0.7,
            "stable": 0.95,
            "stat": {"raw": 1, "scaled": 1},
            "learned": {"raw": 1, "scaled": 1},
        }
        proposals = {
            m + "_" + s: [3, 4]
            for m in ("learned", "stat", "confirmed")
            for s in ("joint", "grow5", "grow9")
        }
        record = {"limits": limits, "images": {"x": [5, proposals]}}
        results = compare(prior, record)
        self.assertEqual(results["confirmed_grow5"]["x"], [5, 3, 4])
        self.assertEqual(results["fallback_confirmed_grow5"], prior)
        proposals["confirmed_grow5"] = [3, 5]
        with self.assertRaises(ValueError):
            compare(prior, record)
        with self.assertRaises(ValueError):
            compare(prior, {"limits": limits})

    def test_logical_and_color_protection(self):
        from unittest.mock import Mock

        from normal_parts.outline_inspector import ShapeInspector

        prior = Mock(route="mobile")
        primary = np.eye(4, dtype=bool)
        gap = ~primary
        prior.predict.return_value = primary
        prior.prior.colors = None
        logical = prior.prior.prior.detector.composition
        logical.predict.return_value = primary
        depth = Mock()
        depth.masks.return_value = {"grow9": gap}
        model = ShapeInspector(prior, None, depth)
        self.assertIs(model.predict(None), primary)
        logical.predict.return_value = np.zeros_like(primary)
        self.assertIs(model.predict(None), gap)
        colors = Mock()
        colors.limits = {"1.0": [1.0]}
        colors.fields.return_value = [np.full((4, 4), 2, "f")]
        prior.prior.colors = colors
        self.assertIs(model.predict(None), primary)
