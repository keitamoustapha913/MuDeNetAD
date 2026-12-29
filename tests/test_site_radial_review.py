import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_radial_review as review


class RadialReviewTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-27:28, -27:28]
        self.pattern = np.uint8(abs(np.hypot(x, y) - 17) < 5) * 180
        self.model = SimpleNamespace(
            pattern=self.pattern,
            population=SimpleNamespace(radius=9, count=1, cutoff=0),
            boundary=np.ones((120, 120), bool),
        )
        self.im = np.zeros((120, 120, 3), "B")
        self.points = np.array([[2, 60, 60]])
        self.limits = (np.zeros(32), 5, np.full(2, 0.5), 0.7)

    def test_band_preserves_center_and_exterior(self):
        p = review.radial(self.pattern, 27, 27, 27).mean(1)
        m = review.band((55, 55), 27, 27, 27, p)
        self.assertTrue(m[27, 44])
        self.assertFalse(m[27, 27] or m[27, 53])

    def test_no_closed_band(self):
        for p in (np.ones(28), np.arange(28)):
            self.assertIsNone(review.band((55, 55), 27, 27, 27, p))

    def test_rotation_preserves_spectrum(self):
        g = self.pattern.copy()
        g[:20, 25:30] = 0
        points = np.array([[1, 27, 27]])
        np.testing.assert_allclose(
            review.spectrum(g, points, 27),
            review.spectrum(np.rot90(g), points, 27),
            atol=0.01,
        )

    def test_two_scores_must_agree_at_same_scale(self):
        peaks = np.array([[0.9, 0.4, 60, 60, 19], [0.3, 0.8, 60, 60, 35]])
        with patch.object(review, "search", return_value=peaks):
            out = review.predict(self.im, self.points, self.model, self.limits, 0, 0)
        self.assertEqual(set(out), {"scale_only", "direction_only"})

    def test_empty_profile_falls_back_to_learned_band(self):
        peaks = np.array([[0.9, 0.8, 60, 60, 19], [0.6, 0.6, 60, 60, 35]])
        with patch.object(review, "search", return_value=peaks):
            out = review.predict(self.im, self.points, self.model, self.limits, 0, 0)
        np.testing.assert_array_equal(out["measured_band"], out["paired_scale"])
        self.assertTrue(out["paired_scale"].any())

    def test_extra_detection_requires_unchanged_positive_warning(self):
        points = np.repeat(self.points, 2, axis=0)
        for area in (0, 99):
            self.assertFalse(
                review.predict(self.im, points, self.model, self.limits, area, 0)
            )

    def test_unqualified_product_passes_through(self):
        out = review.extend(None, {42: {"enclosed": [1]}}, {}, {}, {})
        self.assertEqual(out[42], {key: [1] for key in review.METHODS})

    def test_adaptive_threshold_keeps_only_peak_band(self):
        p = np.zeros(28)
        p[7:10] = 100
        p[16:21] = 150
        m = review.band((55, 55), 27, 27, 27, p, adaptive=True)
        self.assertTrue(m[27, 46])
        self.assertFalse(m[27, 35])

    def test_unusual_texture_selects_individual_part(self):
        points = np.array([[2, 60, 60], [1, 25, 25]])
        x = np.zeros((2, 32))
        x[1, 5:9] = 9
        with patch.object(review, "spectrum", return_value=x):
            out = review.predict(self.im, points, self.model, self.limits, 100, 100)
        self.assertTrue(out["adaptive_band"][25, 42])
        self.assertFalse(out["adaptive_band"][60, 77])
