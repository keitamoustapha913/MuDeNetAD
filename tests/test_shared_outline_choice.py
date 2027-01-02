import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.shared_outline_choice import Choice, Gain, boundary, features, samples
from normal_parts.shared_surface_retry import Check


class OutlineChoiceTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 96, 3), "B")
        self.image[:, :40] = 255
        self.prior = self.image[:, :, 0] > 0
        self.fine = self.prior.copy()
        self.fine[:, 39] = False
        self.loose = Mock()
        self.loose.options.return_value = {
            "statistical": self.fine,
            "neural": self.fine,
            "joint": self.fine,
        }
        self.extent = Mock()
        self.extent.options.return_value = {"learned": self.prior}
        self.gain = Mock()
        self.choice = Choice(Check(self.loose, self.extent), self.gain)

    def test_horizontal_and_vertical_unsigned_contrast(self):
        for im, m in [
            (self.image, self.prior),
            (self.image.transpose(1, 0, 2), self.prior.T),
        ]:
            np.testing.assert_array_equal(boundary(im, m), [255, 255])
            np.testing.assert_array_equal(boundary(im, ~m), [255, 255])
            np.testing.assert_array_equal(boundary(im, np.zeros_like(m)), [0, 0])

    def test_features_measure_relative_edge_strength(self):
        x = features(self.image, self.prior, self.loose.options.return_value)
        self.assertEqual(x[0], 1)
        self.assertLess(x[3], 0)
        self.assertEqual(x[4], 0)

    def test_gain_can_override_fixed_rule_in_both_directions(self):
        self.gain.predict.return_value = (1, 0)
        out = self.choice.options(self.image, self.prior)
        self.assertIs(out["joint"], self.prior)
        self.assertIs(out["fixed"], self.fine)
        self.assertIs(out["linear"], self.fine)
        self.loose.options.return_value["neural"] = np.zeros_like(self.prior)
        self.gain.predict.return_value = (-1, 1)
        out = self.choice.options(self.image, self.prior)
        self.assertIs(out["fixed"], self.prior)
        self.assertIs(out["joint"], self.fine)

    def test_empty_masks_retry_and_unrelated_masks_stay(self):
        blank = np.zeros_like(self.prior)
        result = self.choice.options(self.image, blank)
        np.testing.assert_array_equal(result["joint"], self.prior)
        outside = ~self.prior
        self.assertIs(self.choice.options(self.image, outside)["joint"], outside)
        self.assertIs(self.choice.options(self.image, self.fine)["joint"], self.fine)
        self.gain.predict.assert_not_called()

    def test_synthetic_changes_leave_source_intact(self):
        self.loose.materials = [SimpleNamespace(mask=self.prior)]
        self.loose.area = np.s_[:, :]
        original = self.image.copy()
        rows = list(samples(self.loose, [self.image], 42))
        self.assertGreater(len(rows), 0)
        self.assertTrue(
            all(i == 0 and np.isfinite(x).all() and abs(y) <= 1 for i, x, y in rows)
        )
        np.testing.assert_array_equal(original, self.image)
        self.loose.materials = []
        fallback = Choice.learn(self.choice.check, [self.image], 42)
        self.assertIsNone(fallback.gain)
        self.assertIs(fallback.options(self.image, self.prior)["joint"], self.fine)

    def test_fit_is_repeatable_and_preserves_rng(self):
        x = np.ones((20, 5))
        x[:, 0] = np.linspace(-1, 1, len(x))
        y = x[:, 0] ** 2 - 0.5
        state = torch.get_rng_state()
        a = Gain.fit(x, y, 7).predict(x)[1]
        b = Gain.fit(x, y, 7).predict(x)[1]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(a, b)
        self.assertLess(np.mean((a - y) ** 2), 0.01)
