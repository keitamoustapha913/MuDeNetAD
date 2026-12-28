import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_surface_contrast as surface


class TestSurface(unittest.TestCase):
    def setUp(self):
        self.region = np.ones((96, 96), bool)
        self.image = np.full((96, 96, 3), 162, "B")

    def test_ineligible_collections(self):
        self.assertIsNone(surface.Surface.learn(None, [], []))
        glint = SimpleNamespace(scale=32, cut=180, region=self.region)
        self.assertIsNone(surface.Surface.learn(glint, [self.image], [self.image]))

    def test_agreement_and_distance_from_discontinuities(self):
        rows = np.zeros((3, 10), "f")
        rows[:, 9] = [8, 16, 24]
        rows[:, 6] = 10

        def color(x):
            return np.full((len(x), 2), -1.0)

        models = [
            (color, lambda x: np.full(len(x), 5.0)),
            (color, lambda x: np.full(len(x), 7.0)),
        ]
        np.testing.assert_array_equal(
            surface.scores(rows, models, 64), [[0, 0], [0, 6], [3, 6]]
        )

    def test_graph_cut_deterministic_without_changing_caller_random_state(self):
        cv.circle(self.image, (48, 48), 10, (90, 90, 90), -1)
        cv.setRNGSeed(7)
        expected = cv.randu(np.empty((10, 10), "f"), 0.0, 1.0)
        cv.setRNGSeed(7)
        a, b = [surface.local_outline(self.image, (48, 48), 32) for _ in range(2)]
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(
            cv.randu(np.empty_like(expected), 0.0, 1.0), expected
        )
        self.assertTrue(a[48, 48])
        self.assertFalse(a[10, 10])

    def test_preserve_prior_and_require_healthy_limit(self):
        m = surface.Surface(self.region, 100, 32, self.region, [], np.ones(2))
        self.assertIs(m.options(None, self.region)[-1], self.region)
        with patch.object(surface, "scores", return_value=np.ones((1, 2))):
            self.assertFalse(m.options(self.image, ~self.region)[-1].any())

    def test_exposed_area_requires_majority_occupancy(self):
        glint = SimpleNamespace(scale=32, cut=100, region=self.region)
        train = np.stack([self.image] * 4)
        train[:3, :10] = 0
        train[:2, 10:20] = 0
        with (
            patch.object(surface, "fit_color"),
            patch.object(surface, "fit_contrast"),
            patch.object(surface, "scores", return_value=np.zeros((1, 2))),
        ):
            m = surface.Surface.learn(glint, train, [self.image])
        self.assertTrue(m.occupied[:10].all())
        self.assertFalse(m.occupied[10:].any())
        with patch.object(surface, "scores", return_value=np.array([[1.0, 0.0]])):
            np.testing.assert_array_equal(
                m.options(self.image, ~self.region)[-1], m.occupied
            )

    def test_fits_have_finite_outputs_and_restore_rng(self):
        t = np.random.default_rng(42).normal(size=(64, 10)).astype("f")
        state = torch.get_rng_state()
        for f in (surface.fit_color, surface.fit_contrast):
            self.assertTrue(np.isfinite(f(t, 7, steps=2)(t)).all())
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
