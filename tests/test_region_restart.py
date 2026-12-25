import json
import unittest
from pathlib import Path

import numpy as np

from normal_parts.region_restart_check import agreement
from normal_parts.region_restart_results import SEEDS


class RegionRestartTests(unittest.TestCase):
    def test_exact_regions(self):
        samples = np.eye(4, dtype="f").repeat(5, axis=0)
        held = np.stack([samples, samples])
        for attempts in (3, 12):
            result = agreement(samples, held, 123, attempts)
            self.assertEqual(result["sizes"], [5] * 4)
            self.assertAlmostEqual(result["loss"], 0)
            self.assertAlmostEqual(result["agreement"], 1)

    def test_fixed_features_and_independent_fits(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads(
            (root / "normal_parts_region_restart_results.json").read_text()
        )
        controls = [
            v for cases in data["fixed_features"].values() for v in cases.values()
        ]
        self.assertEqual(len(controls), 50)
        self.assertEqual(sum(v["3"]["agreement"] > 0.9 for v in controls), 48)
        self.assertEqual(sum(v["12"]["agreement"] > 0.9 for v in controls), 50)
        self.assertIsNone(data["breakfast_box"]["123"]["3"])
        for seed in SEEDS:
            run = data["breakfast_box"][str(seed)]["12"]
            self.assertFalse(any(k.startswith("good/") for k in run["proposals"]))
            key = "logical_anomalies/006"
            t, h, p = run["proposals"][key]
            self.assertGreater(2 * h / (t + p), 0.94)
            for s in ("42", "7"):
                self.assertEqual(run["changes"][s], {key: [t, h, p]})
        others = data["other_products"]
        self.assertEqual(len(others), 4)
        for values in others.values():
            self.assertEqual(values, {"42": None, "7": None})
