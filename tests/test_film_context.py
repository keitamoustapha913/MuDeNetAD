"""Check spatial support, calibration, and training labels for surface bands."""

import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.film import project
from normal_parts.film_context import (
    BandScore,
    examples,
    measurements,
    observe,
    overlaps,
)
from normal_parts.film_layers import blob, overlay, strip


class TestFilmContext(unittest.TestCase):
    def setUp(self):
        self.image = np.full((204, 226, 3), [35, 85, 200], dtype="B")
        self.rows = np.array([[110, 100, 70]])
        self.pose = np.array([[0.8, 0, 0, -20, 20, 110, 100, 70]], dtype="f")
        self.truth = project(self.image.shape[:2], self.pose[0])

    def test_long_view_sees_past_the_local_patch(self):
        short = self.truth.copy()
        short[:, :77] = False
        short[:, 143:] = False
        a, b = [
            measurements(overlay(self.image, mask, 0.2), self.pose)
            for mask in (short, self.truth)
        ]
        self.assertEqual(a.shape, (1, 109))
        np.testing.assert_array_equal(a[:, :37], b[:, :37])
        self.assertGreater(np.linalg.norm(a[:, 37:] - b[:, 37:]), 0.4)
        self.assertIsNone(observe(self.image, None))

    def test_overlap_matches_full_mask_at_image_boundaries(self):
        poses = np.repeat(self.pose, 4, 0)
        poses[:, 5:7] = [[2, 40], [222, 199], [104, 96], [110, 100]]
        poses[:, 1] = [0, 90, 35, 0]
        truth = project(self.truth.shape, poses[0]) | self.truth
        masks = [project(self.truth.shape, p) for p in poses]
        expected = [2 * (m & truth).sum() / (m.sum() + truth.sum()) for m in masks]
        np.testing.assert_allclose(overlaps(poses, truth), expected)
        np.testing.assert_array_equal(overlaps(self.pose, self.truth), [1.0])

    def test_reproducible_layers_and_missing_components(self):
        for shape in (blob, strip):
            a, b = [
                shape(self.truth.shape, self.rows[0], np.random.default_rng(42))
                for _ in range(2)
            ]
            self.assertTrue(a.any())
            np.testing.assert_array_equal(a, b)
        missing = Mock()
        missing.locate.return_value = None
        self.assertIsNone(examples(missing, [self.image], [self.image], 42))

    def test_decision_is_strict_and_uses_best_pose(self):
        model = BandScore(Mock(), slice(37, None), 3.0, 1)
        poses = np.repeat(self.pose, 2, axis=0)
        poses[0, 1] = 90
        values = np.zeros((2, 109), "f")
        model.net.score.return_value = np.array([2.0, 3.0])
        self.assertIsNone(model.predict(self.truth.shape, (values, poses)))
        model.net.score.return_value = np.array([3.5, 4.0])
        np.testing.assert_array_equal(
            model.predict(self.truth.shape, (values, poses)), self.truth
        )
        self.assertIsNone(model.predict(self.truth.shape, None))

    def test_vote_requires_a_common_core(self):
        from normal_parts.film_context import agreement

        a = self.truth.copy()
        b = np.roll(a, 4, 0)
        c = np.roll(a, 8, 0)
        self.assertIsNone(agreement({"short": a, "wide": a}))
        self.assertIsNone(agreement({"short": a, "wide": a, "all": ~a}))
        np.testing.assert_array_equal(agreement({"short": a, "wide": b, "all": c}), b)

    def test_stress_changes_one_variable_at_a_time(self):
        from normal_parts.film_stress import variants

        items = {
            k: (im, m)
            for k, im, m in variants(
                self.image, self.rows[0], np.random.default_rng(132)
            )
        }
        np.testing.assert_array_equal(items["straight"][1], items["tinted"][1])
        self.assertFalse(np.array_equal(items["straight"][0], items["tinted"][0]))
        self.assertFalse(np.array_equal(items["straight"][1], items["curved"][1]))
        self.assertTrue(items["compact"][1].any())
