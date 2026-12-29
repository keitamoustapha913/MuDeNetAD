import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_material_mixture as mixture


class MaterialMixtureTest(unittest.TestCase):
    def test_hue_wraparound(self):
        def sample(hue):
            hsv = np.full((8, 8, 3), (hue, 255, 255), dtype="B")
            return mixture.channels(cv.cvtColor(hsv, cv.COLOR_HSV2BGR))[0, 0]

        self.assertLess(np.linalg.norm(sample(179) - sample(0)), 0.04)
        self.assertGreater(np.linalg.norm(sample(90) - sample(0)), 1.99)

    def test_neighbor_material_cannot_replace_missing_color(self):
        model = torch.nn.Identity(), torch.zeros(2), torch.ones(2)
        values = np.array([[[10, -10], [-10, 10]]] * 17, "f")
        weights = np.array([[1, 0]] * 17, "f")
        weighted = mixture.fractions(model, values, weights)
        equal = mixture.fractions(model, values, np.ones_like(weights))
        np.testing.assert_allclose(weighted[:, 0], 1, atol=1e-6)
        np.testing.assert_allclose(equal, 0.5, atol=1e-6)
        self.assertEqual(weighted.shape, (17, 2))

    def test_limits_ignore_rare_groups_and_use_validation(self):
        train = np.array([[0.2, 0.3, 0.5], [0.4, 0.01, 0.59]])
        val = np.array([[0.1, 0.6, 0.3]])
        np.testing.assert_allclose(mixture.limits(train, val), [0.05, 0, 0.15])

    def test_color_groups_are_learned_without_external_labels(self):
        values = np.tile(np.eye(2, dtype="f"), (4, 8, 1))
        state = torch.get_rng_state()
        model = mixture.fit(values, 42, steps=100)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        query = np.array([[[1, 0]], [[0, 1]]], "f")
        votes = mixture.fractions(model, query, np.ones((2, 1), "f"))
        self.assertNotEqual(*votes.argmax(1))
        # Multiple outputs can describe the same hue. Check separation of the two distributions.
        self.assertLess(np.minimum(*votes).sum(), 0.01)

    def test_abstain_without_reliable_regions(self):
        batch = np.zeros((2, 32, 32, 3), "B")
        with (
            patch.object(mixture.codes, "interiors", return_value=[]),
            patch.object(mixture.codes, "fit", return_value=None),
            patch.object(mixture.codes, "encode", return_value=np.zeros((1, 4, 4, 8))),
            patch.object(mixture, "membership") as membership,
        ):
            self.assertEqual(mixture.review([batch] * 3), {})
            membership.assert_not_called()
