import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import site_inventory as inventory
from normal_parts.site_inventory_check import metrics
from normal_parts.site_motion_inventory import (
    Detector,
    MotionInventory,
    UnstableForeground,
)


class MotionInventoryTests(unittest.TestCase):
    def test_only_decline_known_discovery_failures(self):
        with patch.object(
            Detector,
            "fit",
            side_effect=[UnstableForeground(), ValueError("broken input")],
        ):
            self.assertIsNone(MotionInventory.learn(range(8), [1], 42))
            with self.assertRaisesRegex(ValueError, "broken input"):
                MotionInventory.learn(range(8), [1], 42)

    def test_require_motion_and_calibrate_before_prediction(self):
        detector = Mock(atlases=[])
        with patch.object(Detector, "fit", return_value=detector):
            self.assertIsNone(MotionInventory.learn(range(8), [1], 42))
            detector.calibrate.assert_not_called()
            detector.atlases = [Mock()]
            model = MotionInventory.learn(range(8), [1], 42)
            detector.calibrate.assert_called_once_with([1])
            detector.predict.return_value = (np.float32([[159, 160]]) / 255, [])
            np.testing.assert_array_equal(model.predict(None), [[False, True]])

    def test_motion_only_after_paired_supports_decline(self):
        with (
            patch.object(inventory, "weights"),
            patch.object(
                inventory.VisibleInventory, "learn_from_mass", return_value=None
            ),
            patch.object(inventory.MobileInventory, "learn", return_value=(None, {})),
            patch.object(inventory.MaterialCodes, "learn", return_value=None),
            patch.object(inventory.BorderLink, "learn", side_effect=[Mock(), None]),
            patch.object(MotionInventory, "learn") as fit,
        ):
            inventory.Inventory.learn("a", "b", 7, motion=True)
            fit.assert_not_called()
            result = inventory.Inventory.learn("a", "b", 7, motion=True)
            fit.assert_called_once_with("a", "b", 7)
            self.assertIs(result.model, fit.return_value)

    def test_count_healthy_false_positives_once_in_combined_dice(self):
        result = metrics(
            [
                ("good", 4, 0, 0),
                ("logical_anomalies", 6, 6, 6),
                ("structural_anomalies", 0, 4, 0),
            ]
        )
        self.assertEqual(result["logical_anomalies"]["pooled"], 75)
        self.assertEqual(result["structural_anomalies"]["misses"], 1)
        self.assertEqual(result["combined"]["pooled"], 60)
        self.assertEqual(result["combined"]["mean"], 50)
        self.assertEqual(result["healthy_alarms"], 1)
