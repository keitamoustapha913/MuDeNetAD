import unittest
from unittest.mock import patch

import numpy as np
import torch

from travel_forecast import Forecast, clearances, episodes, fit, gaps
from travel_forecast_audit import audit
from travel_forecast_validation import summarize


class ForecastTests(unittest.TestCase):
    def test_four_margins_are_equivariant_under_reflection(self):
        points = np.random.default_rng(42).random((20, 100, 2))
        a = clearances(points)
        np.testing.assert_allclose(clearances(1 - points), a[[2, 3, 0, 1]])

    def test_nearest_view_hidden_and_shift_does_not_change_features(self):
        x = np.arange(12)[None] * 0.01
        nearest, target = episodes(x, np.random.default_rng(42), 100)
        self.assertTrue((nearest[:, 0] > 0).all())
        self.assertTrue((np.diff(nearest, axis=1) > 0).all())
        self.assertTrue(np.isfinite(nearest).all())
        np.testing.assert_allclose(target, nearest[:, 0])
        np.testing.assert_allclose(gaps(nearest + 0.3), gaps(nearest))
        with self.assertRaises(ValueError):
            episodes(x[:, :11], np.random.default_rng(7), 10)

    def test_training_enables_gradients_locally(self):
        x = np.random.default_rng(42).random((3, 20))
        with torch.no_grad():
            a, _ = fit(x, 42, steps=2)
            self.assertFalse(torch.is_grad_enabled())
        b, _ = fit(x, 42, steps=2)
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))

    def test_only_reachable_edges_expand(self):
        model = Forecast(
            np.array([0.02, 0.08, 0.01, 0.20]), np.array([[0.01, 0.04]] * 4)
        )
        np.testing.assert_allclose(model.limits()["reachable"], [0, 0.08, 0, 0.2])
        mask = np.zeros((20, 30), bool)
        mask[1:-1, 1:-1] = True
        with patch("travel_forecast.interior", return_value=mask):
            fields = model.maps(np.zeros((*mask.shape, 3), "B"))
        for m in fields.values():
            self.assertFalse((m & ~mask).any())
            self.assertFalse((fields["observed"] & ~m).any())

    def test_pinball_loss(self):
        r = summarize(np.array([0.0, 2.0]), np.ones((2, 2)))
        np.testing.assert_allclose(r["loss"], [0.5, 0.5])
        self.assertEqual(r["coverage"], [0.5, 0.5])

    def test_comparison_rejects_changed_control(self):
        old = {"p": {"42": [0.1, [], {"k": {"range": [3, 1, 1]}}]}}
        new = {"p": {"42": [0.1, [], {"k": {"observed": [3, 2, 2]}}]}}
        with self.assertRaisesRegex(ValueError, "range control"):
            audit(old, new, 42, [])
