import unittest

import numpy as np
import torch

from normal_parts.shared_coordinate_field import Field, coordinates, fit, moments
from normal_parts.shared_coordinate_field_probe import compare, pairs, variable_pairs
from normal_parts.shared_coordinate_field_report import compare as compare_masks


class CoordinateTest(unittest.TestCase):
    def test_encode_every_position(self):
        coords = coordinates((17, 23))
        self.assertEqual(coords.shape, (17, 23, 30))
        torch.testing.assert_close(coords[0, 0, :2], torch.tensor([-1.0, -1.0]))
        torch.testing.assert_close(coords[-1, -1, :2], torch.ones(2))
        self.assertTrue(torch.isfinite(coords).all())

    def test_streaming_matches_stacked_statistics(self):
        x = np.random.default_rng(42).standard_normal((12, 8, 7, 3)).astype("f")
        center, scale, mu, var = moments(iter(x))
        np.testing.assert_allclose(center, x.mean((0, 1, 2)), atol=1e-6)
        np.testing.assert_allclose(scale, x.std((0, 1, 2)), atol=1e-6)
        z = (x - center) / scale
        np.testing.assert_allclose(mu, z.mean(0), atol=1e-6)
        np.testing.assert_allclose(var, z.var(0), atol=1e-6)
        with self.assertRaises(ValueError):
            moments([])

    def test_training_repeatable_and_positive_spread(self):
        mu = np.zeros((8, 7, 4), "f")
        state = torch.get_rng_state()
        first = fit(mu, mu, 7, steps=4)
        second = fit(mu, mu, 7, steps=4)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue((first[1] >= 0.01).all())
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_calibration_suppresses_equal_scores_and_detects_new_region(self):
        a = np.zeros((20, 30, 3), "f")
        model = Field([a, a], [])
        model.calibrate([a])
        self.assertFalse(any(m.any() for _, m in model.detect(a, (40, 60))))
        b = a.copy()
        b[4:8, 5:7] = 1
        for _, mask in model.detect(b, (40, 60)):
            self.assertEqual(mask.sum(), 32)
            self.assertTrue(mask[10, 12])

    def test_swap_breaks_spatial_expectation_only(self):
        a = np.indices((40, 60)).transpose(1, 2, 0).astype("f")
        model = Field([a, a], [])
        for step in (1, 8, 32):
            p, q = pairs(a.shape[:2], step, np.random.default_rng(123))
            np.testing.assert_array_equal(abs(p[0] - q[0]) + abs(p[1] - q[1]), step)
            result = list(compare(model, a, p, q))
            self.assertEqual(result, [("global", 0, 256, 256), ("local", 256, 0, 256)])

    def test_photo_overlap_keeps_losses_separate(self):
        def row(hits):
            return [("logical_anomalies", 100, h, 5) for h in hits]

        rows = {"global": row([1, 0, 1, 0, 0]), "net42": row([1, 2, 0, 0, 0])}
        self.assertIn(
            "overlap net42 logical_anomalies 1 1 1 2", list(compare_masks(rows))
        )

    def test_stricter_probe_requires_two_variable_endpoints(self):
        x = np.zeros((4, 4, 2), "f")
        y = x.copy()
        y[2:] = 1
        model = Field([x, y], [])
        a = (np.array([0, 2, 2]), np.array([0, 0, 0]))
        b = (np.array([2, 0, 3]), np.array([1, 1, 1]))
        left, right = variable_pairs(model, a, b)
        np.testing.assert_array_equal(left, [[2], [0]])
        np.testing.assert_array_equal(right, [[3], [1]])
