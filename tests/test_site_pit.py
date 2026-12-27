import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from normal_parts.site_pit import (
    SpotReview,
    alter,
    candidates,
    describe,
    outline,
    separated,
)


class TestSpotReview(unittest.TestCase):
    def setUp(self):
        self.crop = np.full((96, 96, 3), 180, np.uint8)
        cv.circle(self.crop, (32, 48), 6, (20, 20, 20), -1)
        cv.circle(self.crop, (72, 48), 5, (60, 60, 60), -1)

    def test_features_do_not_modify_the_source(self):
        before = self.crop.copy()
        self.assertEqual(len(describe(self.crop, (32, 48))), 84)
        for focused in (True, False):
            alter(self.crop, np.random.default_rng(42), focused)
        np.testing.assert_array_equal(before, self.crop)

    def test_separate_minima(self):
        self.assertEqual(candidates(np.zeros_like(self.crop)), [])
        self.assertEqual([xy for _, xy in separated(self.crop)], [(32, 48), (72, 48)])
        cv.circle(self.crop, (42, 48), 3, (0, 0, 0), -1)
        self.assertEqual(len(separated(self.crop)), 2)

    def test_outline_projects_to_original_coordinates(self):
        m = outline(self.crop, (32, 48), np.array([100, 100, 3]), 96, (180, 200))
        self.assertTrue(m[101, 69])
        self.assertFalse(m[101, 149])
        self.assertFalse(
            outline(
                np.zeros_like(self.crop),
                (32, 48),
                np.array([100, 100, 3]),
                96,
                (180, 200),
            ).any()
        )

    def test_prior_preserved(self):
        prior = np.eye(10, dtype=bool)
        self.assertIs(SpotReview(None, 0).refine(None, prior), prior)

    @patch("normal_parts.site_pit.views")
    def test_pair_requires_neural_support_and_plausible_landmark(self, views):
        p = np.array([[[47.5, 47.5, 1.0], [0, 0, 0]]])
        views.return_value = p, self.crop[None, None]
        mask = np.zeros((96, 96), bool)
        inspector = SimpleNamespace(
            model=SimpleNamespace(radius=48, limit=0),
            segment=outline,
            options=lambda im: {"both": np.zeros_like(mask), "unguarded": mask},
        )
        review = SpotReview(inspector, 0.1)
        self.assertFalse(review.options(self.crop)["review"].any())
        mask[48, 32] = True
        self.assertTrue(review.options(self.crop)["review"][48, 72])
        p[0, 0, 2] = 0
        self.assertFalse(review.options(self.crop)["review"].any())
