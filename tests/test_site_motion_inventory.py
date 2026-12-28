import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import site_inventory as inventory
from normal_parts.detector import foreground_regions, variant_bounds
from normal_parts.site_inventory_check import metrics
from normal_parts.site_motion_inventory import (
    Detector,
    MotionInventory,
    UnstableForeground,
)


class MotionInventoryTests(unittest.TestCase):
    def test_motion_requires_product_support_even_away_from_edges(self):
        template = np.full((12, 20), 0.1)
        template[:4, :8] = 0.9
        edge = (0, 0, 8, 4)
        background = (8, 4, 6, 6)
        self.assertEqual(foreground_regions([background, edge], template), [edge])
        self.assertEqual(foreground_regions([edge], 1 - template), [])

    def test_use_enclosed_variation_only_for_tracked_parts(self):
        support = np.zeros((12, 14), bool)
        support[:, :3] = True
        support[4:8, 6:10] = True
        first, second = Mock(), Mock(support=support)
        detector = Mock(atlases=[first, second], relative={2: Mock()})
        with patch.object(Detector, "fit", return_value=detector) as fit:
            MotionInventory.learn(
                range(8), [1], 42, foreground=True, motion_interior=True
            )
            fit.assert_called_once_with(range(8), 42, foreground=True)
        self.assertNotIn("interior", vars(first))
        expected = support.copy()
        expected[:, :3] = False
        np.testing.assert_array_equal(second.interior, expected)

    def test_calibrate_consensus_and_competing_evidence_independently(self):
        observations = [
            (np.array([[1, 0, 0, 0], [0, 1, 1, 1]]), np.array([0.8, 0.1])),
            (np.array([[1, 1, 1, 1], [0, 0, 0, 0]]), np.array([0.2, 0.5])),
        ]
        self.assertEqual(variant_bounds(iter(observations)), (0.75, 0.4))

    def test_frame_uses_the_corresponding_tracked_region(self):
        first, second = Mock(), Mock()
        motion = Mock()
        detector = Mock(atlases=[first, second], relative={2: motion})
        with patch.object(Detector, "fit", return_value=detector):
            MotionInventory.learn(
                range(8), [1], 42, motion_frame=True, motion_context=True
            )
        self.assertNotIn("footprint", vars(first))
        self.assertIs(second.footprint, motion.footprint)
        detector.calibrate.assert_called_once_with([1], variant_limits=True)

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
            detector.calibrate.assert_called_once_with([1], variant_limits=False)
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
            fit.assert_called_once_with(
                "a",
                "b",
                7,
                foreground=False,
                motion_interior=False,
                motion_context=False,
                motion_frame=False,
            )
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
