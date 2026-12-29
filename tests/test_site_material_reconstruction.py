import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_material_reconstruction import (
    MaterialReconstruction,
    describe,
    errors,
    fit,
    outline,
)


class MaterialReconstructionTests(unittest.TestCase):
    def test_constant_surface_has_no_edge_or_texture(self):
        image = np.full((64, 80, 3), 123, "B")
        features = describe(image)
        self.assertEqual(features.shape, (16, 20, 15))
        for layer in np.split(features, 3, axis=2):
            np.testing.assert_array_equal(layer[:, :, :3], 123)
            np.testing.assert_array_equal(layer[:, :, 3:], 0)

    def test_equal_limit_suppressed_and_disconnected_peak_ignored(self):
        response = np.ones((20, 30), "f")
        region = np.ones_like(response, bool)
        response[2:6, 2:6] = 5
        response[13:16, 13:16] = 4
        self.assertIsNone(outline(response, region, 5))
        np.testing.assert_array_equal(outline(response, region, 4), response == 5)
        self.assertIsNone(outline(np.ones_like(response), region, 0))

    def test_repeatable_training_and_preserved_rng(self):
        x = np.random.default_rng(42).standard_normal((300, 15)).astype("f")
        before = torch.random.get_rng_state()
        first = fit(x, 42, steps=4)
        second = fit(x, 42, steps=4)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        np.testing.assert_array_equal(errors(first, x), errors(second, x))

    def test_calibration_and_existing_predictions(self):
        images = np.random.default_rng(7).integers(256, size=(6, 48, 64, 3), dtype="B")
        with patch(
            "normal_parts.site_material_reconstruction.fit",
            side_effect=lambda x, s: fit(x, s, steps=5),
        ):
            models = MaterialReconstruction.learn(
                [(np.ones((6, 8), bool), 0)], images[:4], images[4:], 42
            )
        self.assertEqual(len(models), 1)
        prior = np.zeros((48, 64), bool)
        for im in images:
            self.assertFalse(MaterialReconstruction.predict(models, im, prior).any())
        prior[3, 3] = True
        self.assertIs(MaterialReconstruction.predict(models, None, prior), prior)
        self.assertEqual(MaterialReconstruction.learn([], images, [], 7), [])
