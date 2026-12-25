import json
import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.outline_completion import OutlineCompletion, gaps
from normal_parts.outline_completion_results import METHODS, audit


class TestOutlineCompletion(unittest.TestCase):
    def test_only_absent_foreground_is_scored(self):
        fg = np.ones((45, 50), bool)
        fg[4:20, 4:20] = False
        fg[22:38, 22:38] = False
        prob = np.ones(fg.shape, "f")
        prob[22:38, 22:38] = 0.1
        labels, scores = gaps(fg, prob)
        self.assertEqual(scores[0], 0)
        np.testing.assert_array_equal(scores[labels] > 0, (~fg) & (prob > 0.5))

    def test_no_contrast(self):
        x = np.zeros((3, 48, 48, 3), np.uint8)
        self.assertIsNone(OutlineCompletion.learn(x, x, 42, steps=1))

    def test_learn_and_calibrate(self):
        x = np.zeros((3, 64, 80, 3), np.uint8)
        x[:, 10:-10, 10:-10] = 160
        state = torch.get_rng_state()
        model = OutlineCompletion.learn(x, x, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(any(mask.any() for mask in model.masks(x[0]).values()))

    def test_impossible_union(self):
        key = "structural_anomalies/001"
        row = {m: [4, 1, 3] for m in METHODS}
        row["learned"] = [4, 2, 3]
        with self.assertRaises(ValueError):
            audit({"images": {key: row}}, {key: row["base"]})

    def test_paired_results(self):
        root = Path(__file__).resolve().parents[1]
        baseline = json.loads(
            (root / "normal_parts_logical_scan_results.json").read_text()
        )["screw_bag"]
        runs = json.loads(
            (root / "normal_parts_outline_completion_results.json").read_text()
        )["screw_bag"]
        self.assertEqual(runs.keys(), baseline.keys())
        for s, run in runs.items():
            self.assertEqual(len(run["images"]), 341)
            report = audit(run, baseline[s]["images"])
            self.assertTrue(report["learned"]["logical_anomalies"]["passed"])
            for other in ("base", "fixed"):
                for metric in ("dice", "mean"):
                    self.assertGreater(
                        report["learned"]["structural_anomalies"][metric],
                        report[other]["structural_anomalies"][metric],
                    )
