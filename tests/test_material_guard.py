import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.material_guard import decision, guarded_fallback, refine
from normal_parts.material_guard_results import replay


class MaterialGuardTests(unittest.TestCase):
    def test_require_evidence(self):
        self.assertEqual(decision(True, 3, 4, True, False), "prior")
        self.assertEqual(decision(True, 4, 4, False, False), "prior")
        self.assertEqual(decision(True, 4, 4, True, False), "residual")
        self.assertEqual(decision(False, 4, 4, True, False), "prior")

    def test_vacancy_preserves_other_alarms(self):
        model = Mock()
        model.inventory.net.limit = 2
        residual = np.array([[False, False, True]])
        missing = np.array([[True, False, False]])
        with patch(
            "normal_parts.material_guard.inspect",
            return_value=(False, 3, 2, residual, missing),
        ):
            actual = refine(model, None, np.ones_like(missing))
        np.testing.assert_array_equal(actual, [[True, False, True]])

    def test_quiet_inventory_preserves_surface(self):
        joint = Mock()
        im = np.zeros((4, 4, 3), np.uint8)
        joint.composition.model.predict.return_value = np.zeros((4, 4), bool)
        joint.surface.masks.return_value = {"global": np.eye(4, dtype=bool)}
        with patch("normal_parts.material_guard.vacancy_mask", return_value=None):
            np.testing.assert_array_equal(
                guarded_fallback(joint, im), np.eye(4, dtype=bool)
            )

    def test_compare_clearing_against_supported(self):
        rows = {"a": [4, 3, 20]}
        data = {"limit": 2, "images": {"a": [4, [3, 20], [True, 3, 3, [0, 0], None]]}}
        results = replay(rows, rows, data)
        self.assertEqual(results["supported"], rows)
        self.assertEqual(results["clear"]["a"], [4, 0, 0])
        with self.assertRaises(ValueError):
            replay(rows, {"a": [4, 2, 6]}, data)
        data["images"]["a"][2][3] = [4, 5]
        with self.assertRaises(ValueError):
            replay(rows, rows, data)
