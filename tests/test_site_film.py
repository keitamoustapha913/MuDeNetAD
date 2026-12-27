import unittest

import numpy as np
import torch

from normal_parts.site_film import (
    SEEDS,
    calibrate,
    film_scores,
    film_train,
    mass,
    overlay,
    proposals,
)
from normal_parts.site_film_results import extend


class FilmTests(unittest.TestCase):
    def test_overlay(self):
        c = np.zeros((96, 96, 3), "B")
        a, b = overlay(c, np.random.default_rng(42))
        self.assertEqual(a.shape, c.shape)
        self.assertEqual(b.shape, (48, 48))
        self.assertGreater(b.max(), 0)
        self.assertEqual(b.min(), 0)
        self.assertGreater(a.max(), 0)
        self.assertFalse(c.any())

    def test_repeat_and_rng(self):
        cubes = np.full((2, 96, 96, 3), 80, "B")
        state = torch.random.get_rng_state()
        a = film_scores(film_train(cubes, 42, 1), cubes)
        b = film_scores(film_train(cubes, 42, 1), cubes)
        self.assertEqual(a.shape, (2, 48, 48))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        np.testing.assert_array_equal(a, b)

    def test_calibration_includes_unreliable_crops(self):
        a = {k: np.full((1, 48, 48), 5, "f") for k in SEEDS}
        b = {k: np.full((1, 48, 48), -1, "f") for k in SEEDS}
        points = np.array([[[64, 64, 3], [0, 0, -1]]])
        floor, limits = calibrate(a, b, points - 1, points)
        self.assertEqual(limits["mean"], 5 * 48 * 48)
        self.assertEqual(limits["filtered"], 0)
        self.assertEqual(mass(b[42])[0], 0)
        masks = proposals(a, points[0], 64, (128, 128), floor, limits)
        self.assertNotIn("mean", masks)
        self.assertIn("validation", masks)
        self.assertFalse(proposals(a, points[0], 64, (128, 128), floor + 1, limits))

    def test_rule_uses_predicted_area_only(self):
        rows = {"a": [10, 5, 5], "b": [4, 1, 3]}
        r = {"mean": {"a": [10, 0, 6], "b": [4, 2, 2]}}
        self.assertEqual(extend(rows, r, "mean"), {"a": r["mean"]["a"], "b": rows["b"]})
        with self.assertRaises(ValueError):
            extend(rows, {"mean": {"a": [9, 3, 5]}}, "mean")

    def test_positions_ignore_spare_and_low_confidence_training_landmarks(self):
        from normal_parts.site_film import Locations

        points = np.array([[[10, 20, 3], [30, 40, 0.1], [80, 80, 4]]])
        val = np.array([[[12, 20, 2], [9, 20, 2], [50, 60, 4]]])
        model = Locations.fit(points, val)
        self.assertEqual(model.limit, 2)
        np.testing.assert_array_equal(model.accepts(points[0]), [True, False, False])
        self.assertIsNone(Locations.fit(points, val + 2))

    def test_spatial_review_recover_low_confidence(self):
        from normal_parts.site_film import Locations

        points = np.array([[[64, 64, 3], [0, 0, -1]]])
        model = Locations.fit(points, points)
        fields = {s: np.ones((1, 48, 48), "f") for s in SEEDS}
        limits = {"synthetic": 1, "repeat": 1}
        points[0, 0, 2] = -2
        self.assertIn(
            "position", model.options(fields, points[0], 64, (128, 128), limits)
        )
        points[0, 0, 0] += 10
        result = model.options(fields, points[0], 64, (128, 128), limits)
        self.assertEqual(set(result), {"position_open", "position_repeat_open"})
