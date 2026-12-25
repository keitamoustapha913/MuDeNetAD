import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.variant_residual import (
    RegisteredFallback,
    VariantResidual,
    components,
    prefer,
    spatial_support,
)
from normal_parts.variant_residual_results import arbitrate, options, verify_live


class VariantResidualTests(unittest.TestCase):
    def test_components_require_local_support_and_foreground(self):
        score = np.zeros((8, 8), np.float32)
        score[1:3, 1:3] = score[5:7, 5:7] = 1
        valid = np.ones_like(score, bool)
        valid[1, 1] = False
        background = np.zeros_like(score)
        background[5:] = 1
        labels, mass = components(score, score * 3, background, valid)
        self.assertEqual(labels[1, 1], 0)
        self.assertEqual(mass[0], 0)
        self.assertEqual(mass[labels[2, 2]], 6)
        self.assertEqual(mass[labels[6, 6]], 0)

    def test_no_group_no_fit(self):
        with patch(
            "normal_parts.variant_residual.appearance_modes",
            return_value=np.zeros(10, int),
        ):
            self.assertIsNone(VariantResidual.learn(None, None, 42))

    def test_group_variation_must_exceed_scatter(self):
        images = np.zeros((4, 64, 64, 3), np.uint8)
        images[2:, :8] = 200
        self.assertEqual(spatial_support(images, np.array([0, 0, 1, 1])).sum(), 512)
        self.assertFalse(spatial_support(images, np.array([0, 1, 0, 1])).any())

    def test_confirm_without_replacing_broader_explanations(self):
        self.assertFalse(prefer(0, 0))
        self.assertFalse(prefer(5, 2))
        self.assertTrue(prefer(6, 3))
        self.assertTrue(prefer(0, 1))
        prior, residual, patches = Mock(), Mock(), Mock()
        im = np.zeros((4, 4, 3), np.uint8)
        prior.predict.return_value = np.eye(4, dtype=bool)
        mask = np.zeros((4, 4), bool)
        mask[0, 0] = True
        residual.masks.return_value = {"wide": mask}
        model = RegisteredFallback(prior, residual, patches, 1)
        self.assertIs(model.predict(im), prior.predict.return_value)
        mask[0, 1] = True
        self.assertIs(model.predict(im), mask)
        patches.masks.assert_not_called()

    def test_priority_precedes_empty_mask_fallback(self):
        r = {"a": [4, 0, 0], "b": [4, 3, 7]}
        before = {"a": [4, 2, 7], "b": [4, 3, 7]}
        evidence = {"images": {k: [4, {"wide": [1, 2]}] for k in r}}
        expected = {"a": [4, 1, 2], "b": [4, 3, 7]}
        self.assertEqual(arbitrate(r, before, evidence, 0.5), expected)
        record = {"route": "context", "support": 10, "active": True, "images": expected}
        verify_live(record, expected, 10, True, "context")
        with self.assertRaises(ValueError):
            verify_live(record, before, 10, True, "context")

    def test_empty_and_existing_masks(self):
        prior = {"good/0": [0, 0, 0], "logical_anomalies/0": [3, 2, 4]}
        record = {
            "limit": 2,
            "images": {
                "good/0": [0, {"wide": [0, 3]}],
                "logical_anomalies/0": [3, {"wide": [3, 8], "tight": [1, 2]}],
            },
        }
        out = options(prior, record)
        self.assertEqual(out["wide_last"]["good/0"], [0, 0, 3])
        self.assertEqual(out["tight_last"], prior)
        self.assertEqual(out["tight_first"]["logical_anomalies/0"], [3, 1, 2])
        record["images"]["logical_anomalies/0"][1]["tight"] = [1, 7]
        with self.assertRaises(ValueError):
            options(prior, record)
