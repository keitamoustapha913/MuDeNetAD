import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.logical_scan import LogicalScan, Repeated
from normal_parts.logical_scan_check import count
from normal_parts.logical_scan_results import summarize, verify


class TestLogicalScan(unittest.TestCase):
    def test_mask_recount(self):
        mask = np.eye(9, dtype=bool)
        self.assertEqual(count(mask, mask[:, ::-1]), [9, 1, 9])
        with self.assertRaises(ValueError):
            count(mask.astype("uint8"), mask)

    def test_clean_pixels_and_misses(self):
        rows = {
            "good/001": [0, 0, 10],
            "logical_anomalies/001": [10, 10, 10],
            "logical_anomalies/002": [20, 0, 0],
            "structural_anomalies/001": [5, 5, 5],
        }
        report = summarize(rows)
        self.assertEqual(report["logical_anomalies"]["dice"], 40)
        self.assertEqual(report["logical_anomalies"]["mean"], 50)
        self.assertEqual(report["logical_anomalies"]["misses"], 1)
        self.assertEqual(report["combined"]["dice"], 50)
        self.assertEqual(report["clean"], 1)

    def test_stationary_only_when_unexplained(self):
        image = np.zeros((10, 12, 3), np.uint8)
        mask = np.zeros(image.shape[:2], bool)
        scan, mass = Mock(), Mock()
        scan.masks.return_value = {"spatial": (mask, [])}
        mass.masks.return_value = {"learned": (mask, [])}
        model = Repeated(scan, 0, mass, {}, Mock())
        with patch(
            "normal_parts.logical_scan.registered", return_value=~mask
        ) as fallback:
            self.assertTrue(model.predict(image).all())
            mass.masks.return_value = {"learned": (mask, [0])}
            mass.footprints.return_value = {"repeat": mask}
            self.assertFalse(model.predict(image).any())
            fallback.assert_called_once()

    def test_missing_model_and_missing_landmarks(self):
        image = np.zeros((12, 8, 3), np.uint8)
        model = LogicalScan(None, "abstain", None)
        self.assertFalse(model.predict(image).any())
        with self.assertRaises(ValueError):
            LogicalScan(None, "spatial", Mock()).predict(image)

    def test_all_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads((root / "normal_parts_logical_scan_results.json").read_text())
        results = verify(root, runs)
        self.assertEqual(len(results), 10)
        for seed in ("42", "7"):
            self.assertEqual(sum(len(d[seed]["images"]) for d in runs.values()), 1568)
            for name in runs:
                self.assertTrue(results[name, seed]["logical_anomalies"]["passed"])
            report = results["pushpins", seed]
            self.assertEqual(report["clean"], 0)
            self.assertEqual(report["logical_anomalies"]["misses"], 0)
            self.assertGreater(report["logical_anomalies"]["mean"], 80)
