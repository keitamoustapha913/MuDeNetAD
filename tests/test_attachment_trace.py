import unittest

import numpy as np

from normal_parts.attachment_trace import Trace, oriented, profile, segments


class TraceTest(unittest.TestCase):
    def test_signed_profiles_and_constant_segments(self):
        shape = np.array([0, 0.2, 1.0])
        paths = np.array([-5, 0, 3])[:, None] * shape
        np.testing.assert_allclose(profile(paths), shape)
        self.assertIsNone(profile(np.zeros((3, 4))))
        self.assertIsNone(profile([]))
        d = np.arange(100)
        np.testing.assert_allclose(
            profile(segments([(d, d + 30)], 10)), np.linspace(0, 1, 21)
        )

    def test_reverse_path_uses_pixel_centers(self):
        x, y = oriented((np.arange(2, 5), np.array([3, 5, 7]), 2), True, 9)
        np.testing.assert_equal(x, [4, 5, 6])
        np.testing.assert_equal(y, [7, 5, 3])

    def setUp(self):
        self.trace = Trace(
            None, np.stack([np.full(30, 2), np.full(30, 4)]), np.array([0, 1])
        )
        self.mask = np.zeros((30, 30), bool)
        self.sample = np.arange(-4, 16)

    def paint(self, start, mid):
        self.trace.paint(
            self.mask, self.sample + 8, self.sample, mid, start, 3, mid[7], 10, 2
        )

    def test_short_gap_marks_only_expected_path(self):
        self.paint(8, np.full(20, 10))
        self.assertTrue(self.mask[10, 8:12].all())
        self.assertEqual(self.mask.sum(), 12)

    def test_displaced_path_includes_visible_tip_and_expected_section(self):
        self.paint(1, np.where(self.sample < 11, 20, 10))
        self.assertTrue(self.mask[20, 5:19].all())
        self.assertTrue(self.mask[10, 8:19].all())
        self.assertFalse(self.mask[:, 19:].any())
        self.assertFalse(self.mask[15].any())

    def test_no_extension_for_unbounded_or_connected_trace(self):
        self.paint(1, np.full(20, 20))
        self.paint(2, np.full(20, 10))
        self.paint(20, np.full(20, 10))
        self.assertFalse(self.mask.any())
