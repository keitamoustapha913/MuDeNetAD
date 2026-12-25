import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.color_corruption import ColorCorruption, indices
from normal_parts.mobile_repair import MobileRepair
from normal_parts.mobile_repair_results import audit


class TestMobileRepair(unittest.TestCase):
    def test_bins(self):
        for value, want in [(0, 0), (255, 64**3 - 1)]:
            image = np.full((17, 17, 3), value, np.uint8)
            self.assertTrue((indices(image) == want).all())

    def test_calibration_and_rng(self):
        x = np.random.default_rng(42).integers(256, size=(4, 32, 32, 3), dtype=np.uint8)
        state = torch.get_rng_state()
        model = ColorCorruption.learn(x[:2], x[2:], 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for image in x[2:]:
            self.assertFalse(model.predict(image).any())

    def test_union(self):
        masks = np.eye(3, dtype=bool)
        scan, outline, color = Mock(), Mock(), Mock()
        scan.predict.return_value = masks[0]
        outline.masks.return_value = {"guarded": masks[1]}
        color.predict.return_value = masks[2]
        self.assertTrue(MobileRepair(scan, outline, color).predict(None).all())
        np.testing.assert_array_equal(
            MobileRepair(scan, None, None).predict(None), masks[0]
        )

    def test_refits(self):
        def load(name):
            path = (
                Path(__file__).resolve().parents[1]
                / f"normal_parts_{name}_results.json"
            )
            return json.loads(path.read_text())["screw_bag"]

        runs, prior, baseline = map(
            load, ("mobile_repair", "outline_completion", "logical_scan")
        )
        self.assertEqual(runs.keys(), baseline.keys())
        for seed, run in runs.items():
            report = audit(run, prior[seed], baseline[seed]["images"])
            self.assertTrue(report["both"]["logical_anomalies"]["passed"])
            for other in ("guarded", "color", "uniform"):
                for metric in ("dice", "mean"):
                    self.assertGreater(
                        report["both"]["structural_anomalies"][metric],
                        report[other]["structural_anomalies"][metric],
                    )
