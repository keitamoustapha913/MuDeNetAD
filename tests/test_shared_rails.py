import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.shared_rails import Rails, Segment, Strip, paint, parallel, profiles


class RailsTest(unittest.TestCase):
    def setUp(self):
        self.a = Segment(110.0, np.array([100.0, 90.0]), np.array([1.0, 0.0]))
        self.b = Segment(90.0, np.array([120.0, 100.0]), np.array([-1.0, 0.0]))
        self.image = np.zeros((200, 220, 3), "B")

    def test_overlap_is_not_full_length(self):
        (row,) = parallel([self.b, self.a], 20)
        self.assertEqual(row.overlap, 80)
        self.assertEqual(row.gap, 10)
        np.testing.assert_array_equal(row.center, [100, 95])

    def test_reject_same_polarity_and_nonoverlapping(self):
        self.assertFalse(list(parallel([self.a, self.a], 20)))
        self.assertFalse(list(parallel([self.a, self.b], 8)))
        self.b.center[0] = 300
        self.assertFalse(list(parallel([self.a, self.b], 20)))

    def test_brightness_extends_asymmetric_strip(self):
        g = self.image[:, :, 0].copy()
        g[87:102, 39:170] = 220
        (row,) = parallel([self.a, self.b], 20)
        sides, ends = profiles(g, row, 20)
        self.assertGreater(sides[0], sides[1])
        self.assertGreater(ends[1], ends[0])
        m = paint(g.shape, row, sides, ends)
        self.assertTrue(m[95, 165])
        self.assertFalse(m[80, 100])

    def test_rotate_projection(self):
        strip = Strip(
            80.0, 10.0, 110.0, np.array([95.0, 100.0]), np.array([[0, 1], [-1, 0]])
        )
        mask = paint((220, 200), strip, [5, 6], [50, 60])
        self.assertTrue(mask[155, 95])
        self.assertFalse(mask[100, 155])

    @patch("normal_parts.shared_rails.strongest")
    def test_calibrate_and_preserve(self, detect):
        aperture = SimpleNamespace(region=np.ones(self.image.shape[:2], bool))
        lengths = SimpleNamespace(width=20)
        detect.side_effect = [SimpleNamespace(overlap=70), SimpleNamespace(overlap=90)]
        model = Rails.learn(aperture, lengths, [self.image], [self.image])
        self.assertEqual(model.limit, 91)
        prior = np.zeros(self.image.shape[:2], bool)
        prior[3, 4] = True
        self.assertIs(model.options(self.image, prior)["complete"], prior)
        self.assertEqual(detect.call_count, 2)

    def test_no_geometry_without_healthy_support(self):
        self.assertIsNone(Rails.learn(None, None, [], []))
