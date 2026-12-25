import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.scale_transfer import ScaleTransfer, paste
from normal_parts.scale_transfer_results import audit, verify


class TestScaleTransfer(unittest.TestCase):
    def test_edit_matches_target(self):
        image = np.zeros((64, 64), np.uint8)
        mask = np.zeros((48, 48), np.uint8)
        mask[6:42, 12:38] = 1
        data = (np.full((2, 48, 48), 220, np.uint8), mask)
        rng = np.random.default_rng(42)
        clean, blank = paste(image, data, rng, False)
        self.assertFalse(clean.any() or blank.any())
        changed, target = paste(image, data, rng, True)
        self.assertGreater(target.sum(), 0)
        self.assertTrue((changed[target > 0.5] > 0).all())
        self.assertLessEqual(target.max(), 1)

    def test_without_recurring_parts(self):
        self.assertIsNone(ScaleTransfer.learn([], [], None, 42))

    def test_strict_calibration_and_odd_dimensions(self):
        net = Mock(
            side_effect=lambda x: torch.full((1, x.shape[1] // 2, x.shape[2] // 2), 4.0)
        )
        model = ScaleTransfer(net, 0.0)
        image = np.zeros((279, 321, 3), np.uint8)
        model.limit = float(model.fields(image)[1].max())
        self.assertFalse(model.predict(image).any())
        model.limit = 0
        self.assertEqual(model.predict(image).shape, image.shape[:2])
        self.assertTrue(model.predict(image).all())

    def test_inconsistent_union(self):
        row = {"prior": [10, 2, 4], "scale": [10, 3, 4], "union": [10, 5, 9]}
        with self.assertRaises(ValueError):
            audit({"images": {"a": row}}, {"images": {"a": {"both": row["prior"]}}})

    def test_two_complete_fits(self):
        root = Path(__file__).resolve().parents[1]

        def load(key):
            return json.loads((root / f"normal_parts_{key}_results.json").read_text())[
                "screw_bag"
            ]

        runs = load("scale_transfer")
        reports = verify(runs, load("mobile_repair"))
        self.assertEqual(reports.keys(), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs[seed]["images"]), 341)
            self.assertEqual(
                report["prior"]["logical_anomalies"]["mean"],
                report["union"]["logical_anomalies"]["mean"],
            )
            self.assertTrue(report["union"]["logical_anomalies"]["passed"])
            for metric in ("dice", "mean"):
                self.assertGreater(
                    report["union"]["structural_anomalies"][metric],
                    report["prior"]["structural_anomalies"][metric],
                )
