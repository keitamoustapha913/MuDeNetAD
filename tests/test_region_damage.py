import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.region_damage import MaterialSurface, RegionDamage
from normal_parts.region_damage_results import METHODS, audit, verify


class TestRegionDamage(unittest.TestCase):
    def test_skip_existing(self):
        prior = Mock()
        prior.predict.return_value = np.eye(10, dtype=bool)
        prior.masks.return_value = dict.fromkeys(
            ("joined", "guarded"), prior.predict.return_value
        )
        material = Mock()
        out = RegionDamage(prior, material).masks(None)
        self.assertTrue(all(v is prior.predict.return_value for v in out.values()))
        material.masks.assert_not_called()

    def test_material_cutoff(self):
        labels = np.zeros((80, 80), int)
        labels[:, 40:] = 1
        context = np.eye(2, dtype="uint8")[labels] * 255
        model = MaterialSurface(None, context, np.array([4.0, 9.0]))
        score = np.zeros((40, 40), "f")
        score[10:13, 10:13] = 5
        score[10:13, 30:33] = 5
        model.raw = Mock(return_value=score)
        common, local = model.masks(np.zeros((80, 80, 3), "uint8"))
        self.assertFalse(common.any())
        self.assertTrue(local[22, 22])
        self.assertFalse(local[22, 62])

    def test_reject_inconsistent_fallback(self):
        row = {key: [8, 0, 0] for key in METHODS}
        row["material"] = [8, 2, 4]
        with self.assertRaisesRegex(ValueError, "fallback"):
            audit(
                {"images": {"a": row}, "limits": [2], "instances": [], "texture": 1},
                {"images": {"a": {"joined": row["prior"]}}},
            )

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_region_damage_results.json").read_text()
        )
        reports = verify(runs, root)["breakfast_box"]
        self.assertEqual(set(reports), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs["breakfast_box"][seed]["images"]), 275)
            result = report["full"]
            self.assertTrue(result["logical_anomalies"]["passed"])
            self.assertTrue(result["combined"]["passed"])
            self.assertGreater(
                result["structural_anomalies"]["dice"],
                report["prior"]["structural_anomalies"]["dice"],
            )

            self.assertLess(
                result["structural_anomalies"]["misses"],
                report["supported"]["structural_anomalies"]["misses"],
            )
            self.assertGreater(
                result["structural_anomalies"]["mean"],
                report["supported"]["structural_anomalies"]["mean"],
            )
