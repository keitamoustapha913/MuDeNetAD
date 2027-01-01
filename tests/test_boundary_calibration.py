import unittest
from unittest.mock import patch

import numpy as np

from boundary_calibration import calibrate, review, thresholds


class CalibrationTest(unittest.TestCase):
    def test_strict_cutoffs_limit_harm_in_calibration_sample(self):
        for size in (1, 5, 20, 100, 301):
            scores = np.random.default_rng(size).random(size)
            q, maximum = thresholds(scores)
            self.assertLessEqual((scores > q).sum(), 0.05 * size)
            self.assertEqual(maximum, max(scores))
        self.assertEqual(thresholds([]), (1.0, 1.0))
        for scores in [[np.nan], [1.01], [-0.01], [[0.4]]]:
            with self.assertRaises(ValueError):
                thresholds(scores)

    def test_uniform_controls_do_not_enter_calibration(self):
        rows = [("uniform", [1], -0.5), ("faded", [0.3], -0.2)]
        with (
            patch("boundary_calibration.pairs", return_value=rows),
            patch("boundary_calibration.decide", side_effect=lambda _, x: x[0]),
        ):
            self.assertEqual(calibrate(None, None, None, 7), (1, 0.3, 0.3))

    def test_equal_score_retains_original(self):
        mask = np.eye(20, dtype=bool)
        edited = mask.copy()
        edited[0, 0] = False
        with (
            patch("boundary_calibration.proposals", return_value={"trim95": edited}),
            patch("boundary_calibration.decide", return_value=0.8),
        ):
            result = review(
                None,
                None,
                {"equal": 0.8, "lower": 0.7},
                np.zeros((20, 20, 3), "B"),
                mask,
            )
        self.assertIs(result["equal"], mask)
        self.assertIs(result["lower"], edited)
