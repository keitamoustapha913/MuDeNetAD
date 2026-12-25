import unittest

import numpy as np

from normal_parts.surface_envelope import grow
from normal_parts.surface_envelope_results import compare


class TestEnvelope(unittest.TestCase):
    def test_isolated_regions(self):
        field = np.full((7, 8), -1.0)
        field[:2, :2] = 1.0
        field[5:, 5:] = 2.0
        self.assertFalse(grow(field, field > 3, (14, 16)).any())
        mask = grow(field, field > 1, (14, 16))
        self.assertEqual(mask.sum(), 24)
        self.assertTrue(mask[10:, 10:].all())

    def test_fallback_keeps_existing_mask(self):
        base = {"a": [10, 5, 6], "b": [4, 0, 0]}
        record = {
            "limits": {"global": 1.0, "local": 0.3},
            "images": {"a": [10, {"local": [1, 1]}], "b": [4, {"local": [2, 3]}]},
        }
        rows = compare(base, record)
        self.assertEqual(rows["local_fallback"], {"a": [10, 5, 6], "b": [4, 2, 3]})
        self.assertEqual(rows["global_fallback"], base)
        record["images"]["a"][1]["local"] = [9, 2]
        with self.assertRaises(ValueError):
            compare(base, record)

    def test_scale_disagreement(self):
        from normal_parts.surface_envelope import prefer_surface

        for policy in ("fallback", "priority", "smaller", "tenfold"):
            self.assertTrue(prefer_surface(0, 20, policy))
            self.assertFalse(prefer_surface(20, 0, policy))
        self.assertTrue(prefer_surface(201, 20, "tenfold"))
        self.assertFalse(prefer_surface(200, 20, "tenfold"))

    def test_live_default_matches_global_fallback(self):
        from unittest.mock import Mock

        from normal_parts.surface_envelope import JointComposition

        logical, surface = Mock(), Mock()
        detector = JointComposition(logical, surface)
        image = np.zeros((5, 7, 3), np.uint8)
        mask = image[:, :, 0] == 0
        logical.predict.return_value = mask
        self.assertIs(detector.predict(image), mask)
        surface.masks.assert_not_called()
        logical.predict.return_value = ~mask
        surface.masks.return_value = {"global": mask, "local": ~mask}
        self.assertIs(detector.predict(image), mask)
