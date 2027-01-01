import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.shared_curvature import Curvature, Inspector, band, excursion, trace


class CurvatureTest(unittest.TestCase):
    def setUp(self):
        self.prior = np.zeros((42, 42), bool)
        self.prior[5:9, 10:14] = True
        self.image = np.zeros((42, 42, 3), "B")
        self.ridge = SimpleNamespace(
            model=SimpleNamespace(parts=SimpleNamespace(typical=600))
        )
        self.detail = SimpleNamespace(
            options=lambda image: {"network": self.prior.copy()}
        )
        self.review = Curvature(self.ridge, self.detail, None, 5.0, 0.0)

    def test_linear_tilt_and_reversing_curves(self):
        arc = np.repeat([0, 1, 2, 2, 1, 0], 5)
        rows = np.stack((np.arange(30), arc, -arc, np.zeros(30)))
        np.testing.assert_array_equal(excursion(rows), [0, 2, 2, 0])

    def test_trace_ignores_isolated_distractor(self):
        signal = np.zeros((2, 21, 30))
        signal[:, 9:12, :] = 1
        signal[0, :, 14] = 0
        signal[0, 17:20, 14] = 1
        np.testing.assert_array_equal(trace(signal), np.zeros((2, 30)))

    def test_band_between_path_and_axis(self):
        m = band(np.full(30, -3), 42, np.eye(2, 3), (42, 42))
        self.assertTrue(m[17:21, 10].all())
        self.assertFalse(m[16, 10])
        self.assertFalse(m[:, 0].any())

    @patch("normal_parts.shared_curvature.tracks", return_value=[])
    @patch("normal_parts.shared_curvature.energy", return_value=1)
    def test_weak_color_only(self, energy, tracks):
        self.assertFalse(self.review.options(self.image, self.prior)["complete"].any())
        different = np.roll(self.prior, 1, axis=0)
        self.assertIs(self.review.options(self.image, different)["complete"], different)
        energy.return_value = 6
        self.assertIs(
            self.review.options(self.image, self.prior)["complete"], self.prior
        )

    def test_curve_preserves_existing_non_color_alarm(self):
        path = (2, np.full(30, 3), np.eye(2, 3), 42)
        with (
            patch("normal_parts.shared_curvature.tracks", return_value=[path]),
            patch("normal_parts.shared_curvature.energy", return_value=6),
        ):
            result = self.review.options(self.image, self.prior)
        self.assertTrue(result["complete"][self.prior].all())
        self.assertTrue(result["complete"][22, 16])

    def test_disabled(self):
        self.assertIsNone(Curvature.learn(None, None, [], []))
        fallback = SimpleNamespace(predict=lambda im: self.prior)
        self.assertIs(Inspector(fallback, None).predict(self.image), self.prior)
