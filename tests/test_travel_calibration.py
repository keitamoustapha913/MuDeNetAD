import unittest
from unittest.mock import patch

import numpy as np

from forecast_inspector import fit_review
from travel_calibration import Calibrated, estimate
from travel_calibration_audit import audit


class CalibrationTest(unittest.TestCase):
    def test_direction_excluded_from_all_training_folds(self):
        values = np.linspace(0, 0.1, 12)[None] + np.arange(4)[:, None]
        calls = []

        def record(source, nearest, seed):
            calls.append(set(source[:, 0]))
            return np.zeros(len(nearest))

        with patch("travel_calibration.predict", side_effect=record):
            result = estimate(values, 42)
        self.assertEqual(result.shape, (4, 3))
        for i in range(4):
            self.assertTrue(all(i not in group for group in calls[i * 4 : i * 4 + 4]))
            self.assertEqual([len(x) for x in calls[i * 4 : i * 4 + 4]], [2, 2, 2, 3])

    def test_alternatives_are_separate(self):
        model = Calibrated(
            np.array([0.01, 0.04, 0.13, 0.2]), np.tile([0.03, 0.12, 0.19], (4, 1))
        )
        bounds = model.limits()
        self.assertEqual([np.count_nonzero(v) for v in bounds.values()], [3, 2, 1])

    def test_rejects_mismatched_refit(self):
        a = {"p": {"42": [0.2, [[0.1], [[0.1, 0.2]]], {}]}}
        b = {"p": {"42": [0.2, [[0.1], [[0.3, 0.1, 0.2]]], {}]}}
        with self.assertRaisesRegex(ValueError, "network forecast"):
            audit(a, b, 42, [])

    def test_unsupported_collection_skipped(self):
        from pathlib import Path

        with (
            patch("forecast_inspector.load_normals", return_value=[]),
            patch("forecast_inspector.discover", return_value=None),
        ):
            self.assertIsNone(fit_review(Path("sample"), 42))
