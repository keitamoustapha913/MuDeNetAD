import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.site_valley import (
    examples,
    fit,
    group,
    inputs,
    logits,
    patches,
    trace,
)
from normal_parts.site_valley_check import disks


class TestValley(unittest.TestCase):
    def setUp(self):
        self.cubes = np.full((24, 96, 96, 3), 145, np.uint8)

    def test_paired_training(self):
        x, d, y = examples(self.cubes, 42)
        self.assertEqual(len(x), 192)
        np.testing.assert_array_equal(d[y], d[~y])
        self.assertTrue(np.all(x[y, 8] > x[~y, 8]))

    def test_profile_is_symmetric_and_finite(self):
        x = np.random.default_rng(42).normal(110, 40, (20, 17)).astype("f")
        x[0] = 0
        self.assertTrue(np.isfinite(inputs(x)).all())
        np.testing.assert_allclose(inputs(x), inputs(x[:, ::-1]), atol=1e-6)

    def test_crop_and_sample_coordinates(self):
        rows = patches(self.cubes, np.random.default_rng(42), 1)
        np.testing.assert_array_equal(rows, self.cubes)
        plane = np.indices((96, 96))[1].astype("f")
        np.testing.assert_allclose(trace(plane, (20, 23), (36, 74)), np.arange(20, 37))

    def test_fit_and_independent_renderer(self):
        x, _, y = examples(self.cubes, 42)
        state = torch.get_rng_state()
        net = fit(x, y, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        profiles, d, labels = disks(self.cubes, 13)
        np.testing.assert_array_equal(d[labels], d[~labels])
        self.assertGreater(np.mean((logits(net, profiles) > 0) == labels), 0.70)

    @patch("normal_parts.site_valley.logits")
    def test_decision_is_independent_of_distance_rule(self, score):
        crop = self.cubes[0]
        self.assertFalse(group(crop, None))
        for x, v in [(30, 0), (41, 30), (72, 60)]:
            cv.circle(crop, (x, 48), 3, (v, v, v), -1)
        score.return_value = np.array([1.0, -1.0])
        self.assertEqual([p for _, p in group(crop, None)], [(30, 48), (41, 48)])
        score.return_value = np.array([-1.0, 1.0])
        self.assertEqual([p for _, p in group(crop, None)], [(30, 48), (72, 48)])
        score.return_value = np.array([-1.0, -1.0])
        self.assertFalse(group(crop, None))
