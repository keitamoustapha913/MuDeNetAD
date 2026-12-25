import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.residual_object import ResidualObject, residual
from normal_parts.residual_object_results import bounded, verify


class ResidualTests(unittest.TestCase):
    def test_exclude_occupied_and_keep_largest(self):
        image = np.zeros((80, 80), np.uint8)
        occ = np.zeros_like(image, bool)
        occ[10:30, 10:30] = True
        image[10:20, 10:20] = 55
        image[40:48, 40:48] = 65
        image[60:65, 60:65] = 55
        mask = residual(image, occ, np.ones_like(occ), 0.5)
        self.assertEqual(mask.sum(), 64)
        self.assertTrue(mask[45, 45])
        self.assertFalse(mask[15, 15])
        self.assertFalse(residual(image, ~np.ones_like(occ), occ, 0.5).any())

    def test_long_artifact_and_existing_prediction(self):
        model = ResidualObject(None, None, None, None, {})
        blank = np.zeros((6, 6), bool)
        area = np.eye(6, dtype=bool)
        model.masks = Mock(
            return_value={"upper_extent": area, "upper_area_expanded": area}
        )
        self.assertIs(model.refine(None, area), area)
        model.masks.assert_not_called()
        self.assertIs(model.refine(None, blank), blank)
        model.masks.return_value["upper_extent"] = blank
        self.assertIs(model.refine(None, blank), area)
        rows = {"a": {"upper_area_expanded": [10, 0, 9], "upper_extent": [10, 0, 0]}}
        self.assertEqual(bounded(rows, {"a": [10, 0, 0]})["a"], [10, 0, 9])

    def test_all_controls(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_residual_object_results.json").read_text()
        )
        for s, report in verify(runs, root)["screw_bag"].items():
            old = report["prior"]
            new = report["bounded_expanded"]
            self.assertEqual(new["logical_anomalies"], old["logical_anomalies"])
            self.assertEqual(new["clean"], old["clean"])
            current = new["structural_anomalies"]
            self.assertEqual(current["misses"], 9)
            self.assertAlmostEqual(
                current["dice"], {"42": 82.25, "7": 81.49}[s], places=2
            )
            for other in (
                "bounded",
                "upper_area_expanded_fallback",
                "upper_joint_fallback",
                "prior",
            ):
                self.assertGreater(
                    current["dice"], report[other]["structural_anomalies"]["dice"]
                )
        runs["screw_bag"]["42"]["images"]["structural_anomalies/065"][
            "upper_area_expanded"
        ] = [1699, 0, 0]
        with self.assertRaisesRegex(ValueError, "expansion"):
            verify(runs, root)
