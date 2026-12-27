import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.site_manifold import (
    POLICIES,
    SurfaceReview,
    descriptors,
    peak,
    project,
)
from normal_parts.site_manifold_results import fill


class TestSurfaceReview(unittest.TestCase):
    def test_gap_is_invariant_to_score_scaling(self):
        from normal_parts.site_manifold import confidence_gap

        x = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(confidence_gap(x, -1), confidence_gap(3 * x + 4, 1))

    def test_votes_require_same_pixels(self):
        from normal_parts.site_manifold_vote import vote

        predictions = [
            np.array([1, 1, 0], bool),
            np.array([0, 1, 1], bool),
            np.zeros(3, bool),
        ]
        np.testing.assert_array_equal(vote(predictions, 2), [False, True, False])
        with self.assertRaises(ValueError):
            vote(predictions, 4)

    def test_features_use_multiple_scales(self):
        im = np.full((96, 96, 3), 80, "uint8")
        z = descriptors(im)
        self.assertEqual(z.shape, (32, 32, 27))
        for i in range(6, 27, 6):
            self.assertFalse(z[:, :, i : i + 3].any())

    def test_limit_peak_to_inside_of_part(self):
        field = np.zeros((32, 32), "f")
        field[:5, :5] = 100
        field[12:17, 14:19] = 1
        self.assertEqual(peak(field, 10), (1, 14, 16))

    def test_projection_selects_one_blob(self):
        field = np.zeros((32, 32), "f")
        field[12:17, 14:19] = 1
        field[7:11, 7:11] = 0.8
        mask = project(
            field, np.array([64, 64, 3]), 64, (128, 128), peak(field, 10), 0.25
        )
        self.assertTrue(mask[58, 66])
        self.assertFalse(mask[38, 38])

    def test_dont_project_background(self):
        field = np.zeros((32, 32), "f")
        self.assertFalse(
            project(field, np.array([1, 1]), 64, (80, 80), (1, 4, 5), 0.25).any()
        )

    def test_keep_nonempty(self):
        prior = np.eye(10, dtype=bool)
        self.assertIs(SurfaceReview.refine(Mock(), None, prior), prior)

    def test_replay_preserves_warnings_and_counts_false_alarms(self):
        old = {"a": [4, 0, 2], "b": [0, 0, 0]}
        record = {k: {} for k in POLICIES}
        record["central"] = {"a": [4, 4, 4], "b": [0, 0, 3]}
        self.assertEqual(fill(old, record, "central"), {"a": [4, 0, 2], "b": [0, 0, 3]})
