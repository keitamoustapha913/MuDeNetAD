import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_span_votes as span


class SpanTests(unittest.TestCase):
    def test_sizes_and_gap_are_orientation_independent(self):
        images = np.zeros((5, 16, 24, 3), dtype="B")
        images[:, 4:12, 2:4, 2] = 255
        images[:, 6:10, 20:22, 2] = 255
        images[:, 8, 4:20, 1] = 200
        ref = np.array([[3, 8, 2, 8], [21, 8, 2, 4]])
        h = span.measure_link(images, ref, 3)
        v = span.measure_link(images.transpose(0, 2, 1, 3), ref[:, [1, 0, 3, 2]], 3)
        self.assertEqual((h[0], v[0]), (0, 1))
        for a, b in zip(h[1:], v[1:], strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(h[4][0], [8, 4])
        fg, proj, sizes, left, right = h[2:]
        out = span.linkmask(
            fg[0], proj[0], sizes[0], left, right, np.array([[4, 4], [8, 8]]), [0, 1]
        )
        self.assertTrue(out[1, 8, 10])
        self.assertFalse(out[1, 4, 2])
        self.assertTrue(out[2, 4, 2])
        self.assertTrue((out[2] <= out[3]).all())

    def test_calibration_excludes_unknown_sizes_and_appearance(self):
        hist = np.array([[0.0], [8.0], [1.0], [0.0], [4.0]])
        sizes = np.array([[5, 5], [9, 9], [5, 6], [5, 7], [9, 9]])
        scene = np.array([0, 1, 0, 0, 1])
        size, color = span.plausible(
            hist, sizes, scene[:2], scene, np.repeat(scene[:, None], 2, axis=1), 1
        )
        np.testing.assert_array_equal(size, [False, True])
        np.testing.assert_array_equal(color, [True, False])

    def test_disagreeing_healthy_predictions_decline_neural_check(self):
        images = np.zeros((4, 16, 24, 3), dtype="B")
        images[:, 4:12, 2:4, 2] = 255
        images[:, 6:10, 20:22, 2] = 255
        ref = np.array([[3, 8, 2, 8], [21, 8, 2, 4]])
        votes = np.array([0, 1, 0, 1])
        with (
            patch.object(span.discovery, "appearance_modes", return_value=votes[:2]),
            patch.object(span, "classify", side_effect=[votes, 1 - votes, votes]),
        ):
            result = span.compare(images, ref, 2, 1, 42)
        self.assertFalse(result.any())
