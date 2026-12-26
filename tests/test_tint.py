import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.tint import Tint, TintInspector, support
from normal_parts.tint_results import compare


class TestTint(unittest.TestCase):
    def test_only_variant_pixels_within_object(self):
        centers = np.zeros((2, 12, 16, 3), np.float32)
        centers[1, 2:7] = 120
        template = np.ones((12, 16))
        template[:, 8:] = 0
        region, faint, broad = support(centers, template)
        self.assertEqual(region.sum(), 40)
        self.assertFalse((region & ~faint).any())
        self.assertFalse((faint & ~broad).any())

    def test_missing_material_suppresses_replacement(self):
        region = np.ones((10, 20), bool)
        model = Tint(
            None, None, None, None, region, {"max": [10, 20, 5]}, region, region, None
        )
        for missing in (4, 6):
            model.measure = Mock(
                return_value=([200, 500, missing], region, region * 3, region, region)
            )
            masks = model.masks(None)
            self.assertIn("unrestricted", masks)
            self.assertEqual("faint" in masks, missing <= 5)

    def test_reject_inconsistent_nested_counts(self):
        record = {
            "limits": {"max": [1, 1, 1], "area": 50},
            "images": {"a": [10, {"full": [4, 12], "weak": [5, 8]}]},
        }
        with self.assertRaises(ValueError):
            compare({"a": [10, 0, 0]}, record)
        with self.assertRaises(ValueError):
            compare({}, record)

    def test_preserve_prior_without_supported_color_change(self):
        prior = Mock()
        inspector = TintInspector(prior, Mock())
        inspector.tint.masks.return_value = {"unrestricted": np.ones((8, 8), bool)}
        self.assertIs(inspector.predict(None), prior.predict.return_value)
