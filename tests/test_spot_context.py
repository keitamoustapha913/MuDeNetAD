import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.spot_context import (
    SpotContext,
    SpotDetector,
    features,
    peaks,
    rings,
    synthesize,
)
from normal_parts.spot_context_results import audit


class SpotTests(unittest.TestCase):
    def test_find_center_without_product_coordinates(self):
        image = np.full((128, 128, 3), 200, np.uint8)
        self.assertEqual(len(peaks(image)), 0)
        image[42:49, 74:81] = 40
        image[5:12, 5:12] = 0
        np.testing.assert_array_equal(peaks(image)[:, :2], [[77, 45]])

    def test_relative_features_ignore_uniform_shift_and_rotation(self):
        x = np.random.default_rng(42).integers(50, 150, (4, 41, 41, 3), dtype=np.uint8)
        a, b = rings(x), rings(np.rot90(x + 25, axes=(1, 2)))
        self.assertFalse(np.allclose(features(a, "raw"), features(b, "raw")))
        for mode in ("relative", "ratio"):
            np.testing.assert_allclose(features(a, mode), features(b, mode), atol=1e-8)

    def test_edits_repeat_and_preserve_original(self):
        x = np.full((6, 41, 41, 3), 175, np.uint8)
        a = synthesize(x, 7)
        np.testing.assert_array_equal(a, synthesize(x, 7))
        self.assertTrue((x == 175).all())
        self.assertLess(a.mean(), 175)

    def test_no_spots_and_preservation(self):
        model = SpotContext(None, 64, {}, {})
        with patch("normal_parts.spot_context.spots", return_value=[]):
            self.assertEqual(model.proposals(None, None), {})
        prior = Mock()
        mask = np.eye(10, dtype=bool)
        prior.predict.return_value = mask
        self.assertIs(SpotDetector(prior, None, model).predict(None), mask)

    def test_reject_inconsistent_union(self):
        masks = {
            "relative": [10, 2, 3],
            "ratio": [10, 1, 1],
            "color": [10, 5, 6],
            "padded": [10, 6, 9],
            "disk": [10, 6, 10],
        }
        with self.assertRaises(ValueError):
            audit({"a": [10, 0, 0]}, {"images": {"a": [10, masks]}})

    def test_standalone_is_independent_of_prior_predictions(self):
        from normal_parts.spot_context_results import standalone

        masks = {k: [10, 4, 6] for k in ("ratio", "color", "disk", "padded")}
        key = "structural_anomalies/x"
        rows = {
            key: [10, 9, 10],
            "logical_anomalies/y": [10, 0, 0],
            "good/z": [0, 0, 0],
        }
        study = {
            "images": {
                key: [10, masks],
                "logical_anomalies/y": [10, {}],
                "good/z": [0, {}],
            }
        }
        self.assertEqual(standalone(rows, study)["color"]["hits"], [key])
        self.assertFalse(audit(rows, study)["color"]["changes"])
