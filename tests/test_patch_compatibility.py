import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.patch_compatibility import (
    LocalCompatibility,
    PatchFallback,
    features,
    perturb,
)
from normal_parts.patch_compatibility_results import add_patches


class PatchCompatibilityTests(unittest.TestCase):
    def test_context_shifts_do_not_wrap(self):
        index = torch.arange(80)
        moved = perturb(index, (8, 10), 2)
        self.assertTrue(((0 <= moved) & (moved < 80)).all())
        self.assertTrue(((index % 10 - moved % 10).abs() <= 2).all())
        self.assertTrue(((index // 10 - moved // 10).abs() <= 2).all())

    def test_live_fallback_respects_prior(self):
        prior, patches = Mock(), Mock()
        image = np.zeros((4, 4, 3), np.uint8)
        prior.predict.return_value = np.eye(4, dtype=bool)
        model = PatchFallback(prior, patches)
        self.assertIs(model.predict(image), prior.predict.return_value)
        patches.masks.assert_not_called()
        prior.predict.return_value = np.zeros((4, 4), bool)
        patches.masks.return_value = {"0.98": np.ones((4, 4), bool)}
        self.assertTrue(model.predict(image).all())
        prior.predict.assert_called_with(image, guard=True)

    def test_constant_features(self):
        v = features(np.full((32, 40, 3), 120, np.uint8))
        self.assertEqual(v.shape, (8, 10, 20))
        self.assertTrue(np.isfinite(v).all())
        np.testing.assert_allclose(v[..., 5:10], 0, atol=0.05)

    def test_suppress_known_hotspot(self):
        field = np.zeros((8, 8), np.float32)
        field[1, 1] = field[6, 6] = 5
        normal = np.zeros_like(field)
        normal[1, 1] = 4
        model = LocalCompatibility(None, normal, {"max": 2})
        mask = model.project(field, (32, 32))["max"]
        self.assertFalse(mask[4, 4])
        self.assertTrue(mask[24, 24])
        self.assertEqual(mask.sum(), 16)

    def test_only_empty_predictions_change(self):
        prior = {"x": [5, 1, 1], "y": [4, 0, 0]}
        record = {
            "limits": {"0.9": 1, "0.98": 2, "1.0": 3},
            "images": {"x": [5, {"0.9": [5, 5]}], "y": [4, {"0.9": [2, 4]}]},
        }
        results = add_patches(prior, record)
        self.assertEqual(results["0.9"], {"x": [5, 1, 1], "y": [4, 2, 4]})
        self.assertEqual(results["1.0"], prior)
        record["images"]["y"][0] = 7
        with self.assertRaises(ValueError):
            add_patches(prior, record)
