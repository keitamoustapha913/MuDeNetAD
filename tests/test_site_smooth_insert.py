import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_smooth_insert as smooth
from normal_parts.site_strip import Strip


class SmoothInsertTests(unittest.TestCase):
    def setUp(self):
        self.photo = np.full((120, 180, 3), 80, "B")
        self.lines = np.array([[20, 60, 120, 60, 5], [20, 60.3, 120, 60.3, 5.6]], "f")
        self.f = np.array([[54, 5, 220, 10, 5, 3], [53, 5.6, 155, 8, 2, 1]], "f")

    def test_limit_to_shared_length_and_resample(self):
        after = smooth.join(self.photo, self.f, self.lines, 45)
        np.testing.assert_array_equal(after[:, 0], [100, 100])
        np.testing.assert_array_equal(after[:, 2], 80)
        np.testing.assert_array_equal(after[:, 3:], 0)
        np.testing.assert_array_equal(self.f[:, 0], [54, 53])

    def test_require_location_width_and_minimum_support(self):
        for column, delta in [(1, 3), (4, 5)]:
            lines = self.lines.copy()
            lines[1, column] += delta
            np.testing.assert_array_equal(
                smooth.join(self.photo, self.f, lines, 45), self.f
            )
        np.testing.assert_array_equal(
            smooth.join(self.photo, self.f, self.lines, 53), self.f
        )

    def test_override_requires_stronger_score(self):
        model = Strip((0, 0, 180, 120), 18, lambda f: f[:, 0], 60, 100)
        with patch.object(
            smooth.site_strip, "pairs", return_value=(self.f, self.lines)
        ):
            self.assertEqual(
                set(smooth.predict(self.photo, 0, (model, 90), 115)),
                {"joined_core", "joined_extent"},
            )
            self.assertFalse(smooth.predict(self.photo, 1, (model, 90), 115))
            self.assertFalse(smooth.predict(self.photo, 0, (model, 100), 115))

    def test_geometry_from_healthy_endpoints(self):
        pair = np.array([[[10, 20], [120, 130]], [[20, 80], [30, 40]]])
        with (
            patch.object(smooth.extent_sets, "modes", return_value=[115, 171]),
            patch.object(smooth.extent_dense, "teachers", return_value=pair),
        ):
            self.assertEqual(
                smooth.support([self.photo] * 4), ((10, 20, 111, 111), 115)
            )

    def test_no_recurring_lengths_abstains(self):
        self.assertIsNone(smooth.support([self.photo] * 8))
