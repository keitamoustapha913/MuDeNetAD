import unittest

import numpy as np

from normal_parts import site_periodic_tint as review


class PeriodicTintTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((100, 200, 3), "B")
        self.image[:, 60:150, 1] = 40
        self.image[:, 125:] += 150
        self.row = (12, np.array([100, 50]), np.array([8, 0]))

    def test_limit_tie_and_mismatched_pitch_preserve_existing_warning(self):
        for limit, lag in [(12, 4), (10, 6)]:
            self.assertEqual(
                review.predict(self.image, self.row, limit, 1, lag, 100, 23),
                (None, None),
            )

    def test_span_stops_at_bright_segment_and_respects_axis_reversal(self):
        wide, dim = review.predict(self.image, self.row, 10, 1, 4, 100, 23)
        self.assertTrue(wide[50, 140])
        self.assertFalse(dim[50, 140])
        self.assertTrue(dim[50, 100])
        self.assertFalse(dim[50, 40])
        rev = (*self.row[:2], -self.row[2])
        for a, b in zip(
            (wide, dim), review.predict(self.image, rev, 10, 1, 4, 100, 23), strict=True
        ):
            np.testing.assert_array_equal(a, b)

    def test_peak_recovers_periodic_color_and_excludes_bright_windows(self):
        _, x = np.indices((100, 160))
        im = np.full((100, 160, 3), 80, "B")
        im[:, :, 0] = (80 + 40 * np.cos(x * np.pi / 2)).astype("B")
        box = (0, 0, 160, 100)
        self.assertIsNone(review.peak(im, box, 1, 0))
        score, _, frequency = review.peak(im, box, 150, 0)
        self.assertGreater(score, 0)
        np.testing.assert_array_equal(frequency, [8, 0])

    def test_missing_reference_skips_loading(self):
        self.assertEqual(list(review.inspect(None, [], [], None, [])), [])
