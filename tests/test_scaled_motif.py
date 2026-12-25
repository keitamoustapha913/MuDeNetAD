import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.scaled_motif import ScaledMotif
from normal_parts.scaled_motif_results import audit, verify


class MotifTests(unittest.TestCase):
    def test_strict_calibration_and_empty_only(self):
        model = ScaledMotif(None, {"validation": 0.6, "training": 0.7})
        area = np.eye(5, dtype=bool)
        model.proposals = Mock(return_value=(0.7, area))
        self.assertIs(model.refine(None, area), area)
        model.proposals.assert_not_called()
        self.assertFalse(model.refine(None, np.zeros_like(area)).any())
        self.assertIs(model.masks(None)["validation"], area)
        model.proposals.return_value = (0.71, area)
        self.assertIs(model.refine(None, np.zeros_like(area)), area)

    def test_inconsistent_nested_results(self):
        masks = {"validation": [10, 2, 2], "both": [10, 1, 1]}
        with self.assertRaisesRegex(ValueError, "Inconsistent calibration"):
            audit(
                {
                    "limits": {"validation": 0.5, "training": 0.6},
                    "images": {"a": masks},
                },
                {"a": [10, 0, 0]},
            )

    def test_replay(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads((root / "normal_parts_scaled_motif_results.json").read_text())
        for s, report in verify(runs, root)["screw_bag"].items():
            old = report["prior"]
            new = report["both_fallback"]
            self.assertEqual(new["logical_anomalies"], old["logical_anomalies"])
            self.assertEqual(new["clean"], old["clean"])
            previous = old["structural_anomalies"]
            current = new["structural_anomalies"]
            self.assertEqual(current["misses"], previous["misses"] - 1)
            self.assertGreater(current["mean"], previous["mean"])
            self.assertAlmostEqual(
                current["dice"], {"42": 81.71, "7": 80.66}[s], places=2
            )
