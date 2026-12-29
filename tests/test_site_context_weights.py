import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_context_weights as context


class ContextWeightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        data = rng.normal(size=(42, 64, 6)).astype("f") * 10
        data[:, -1] = 2 * data[:, 0]
        cls.model = context.Relations.learn(data[:30], data[30:36], side=8)
        cls.data = data[36:]

    def test_selects_correlated_distant_source(self):
        self.assertEqual(self.model.sources[0, 0], 63)
        coords = np.stack(np.indices((8, 8)), -1).reshape(-1, 2)
        d = abs(coords[:, None] - coords[self.model.sources]).max(-1)
        self.assertTrue((d >= 3).all())

    def test_target_and_its_neighbors_are_hidden(self):
        altered = self.data.copy()
        altered[:, [0, 1, 8, 9, 18]] += 1000
        y, p = self.model.predict(self.data)
        y2, p2 = self.model.predict(altered)
        self.assertFalse(torch.equal(y[:, 0], y2[:, 0]))
        torch.testing.assert_close(p[:, 0], p2[:, 0])
        self.assertTrue((p[:, :, 0] == 0).all())

    def test_fit_deterministic_normalized_weights(self):
        group = (self.model.evidence, *self.model.predict(self.data))
        old = torch.random.get_rng_state()
        results = [
            context.weights(self.model, context.fit([group], 42, steps=4))
            for _ in range(2)
        ]
        torch.testing.assert_close(old, torch.random.get_rng_state())
        torch.testing.assert_close(*results)
        torch.testing.assert_close(results[0].sum(1), torch.ones((64, 6)))

    def test_target_does_not_contribute_to_training(self):
        with patch.object(context, "fit") as fit:
            context.transfer({"a": (None, "one"), "b": (None, "two")}, "a", 7)
            fit.assert_called_once_with(["two"], 7)

    def test_held_out_calibration_excludes_extreme_itself(self):
        values = np.array([[1], [1], [10], [16], [41]], "f")
        np.testing.assert_array_equal(context.calibrated(values, 3), [[False], [True]])
        with self.assertRaises(ValueError):
            context.calibrated(values, 1)
        with self.assertRaises(ValueError):
            context.prepare(np.zeros((96, 256, 6)))

    def test_combined_alarm_requires_three_distinct_windows(self):
        errors = np.random.default_rng(3).uniform(size=(12, 256))
        errors[-1, 100:160] += 5
        maps = context.masks(errors, 10)
        np.testing.assert_array_equal(maps[-1], np.sum(maps[:-1], axis=0) >= 3)
        self.assertTrue(maps[-1][-1].any())
