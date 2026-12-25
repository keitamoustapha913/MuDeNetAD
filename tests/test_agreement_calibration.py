import json
import unittest
from pathlib import Path

import numpy as np

from normal_parts.agreement_calibration import complete, levels
from normal_parts.agreement_calibration_results import audit, subset
from normal_parts.consensus_results import expected


class CalibrationTests(unittest.TestCase):
    def test_complete_receptive_field(self):
        field = np.ones((20, 30), dtype="f")
        copy = complete(field)
        self.assertEqual(np.isfinite(copy).sum(), 8 * 18)
        self.assertEqual(copy[6, 6], 1.0)
        self.assertTrue(np.isneginf(copy[0, -1]))
        self.assertTrue(np.isneginf(copy[-6, 6]))
        self.assertTrue(np.all(field == 1))

    def test_thresholds(self):
        limits = levels(
            np.array([[8, 1], [9, 0], [3, 4], [2, 5]]), np.array([[2, 1], [5, 7]])
        )
        np.testing.assert_array_equal(limits["held"], [5, 7])
        np.testing.assert_array_equal(limits["all"], [9, 7])
        self.assertTrue((limits["tail"] >= limits["all"]).all())

    def test_subset_rejects_an_extra_false_pixel(self):
        with self.assertRaises(ValueError):
            subset({"a": [10, 2, 6]}, {"a": [10, 5, 8]})

    def test_replay(self):
        root = Path(__file__).resolve().parents[1]
        rows, _ = expected(root)
        prior = json.loads(
            (root / "normal_parts_patch_agreement_results.json").read_text()
        )
        data = json.loads(
            (root / "normal_parts_agreement_calibration_results.json").read_text()
        )
        self.assertEqual(data.keys(), rows.keys())
        for name, pairs in rows.items():
            self.assertEqual(data[name].keys(), pairs.keys())
            for seed, base in pairs.items():
                reports = audit(data[name][seed], base, prior[name][seed])
                final = reports["guard_tail"]
                self.assertEqual(data[name][seed]["report"], final)
                self.assertEqual(final["clean"], reports["prior"]["clean"])
                self.assertEqual(
                    final["logical_anomalies"], reports["prior"]["logical_anomalies"]
                )
                if name in {"breakfast_box", "splicing_connectors"}:
                    for key in ("mean", "misses"):
                        before = reports["prior"]["structural_anomalies"][key]
                        after = final["structural_anomalies"][key]
                        if key == "mean":
                            self.assertGreater(after, before)
                        else:
                            self.assertLess(after, before)
                for metric in ("logical_anomalies", "combined", "structural_anomalies"):
                    self.assertTrue(final[metric]["passed"])

    def test_adapter(self):
        from unittest.mock import Mock

        from normal_parts.agreement_calibration import AgreementContext

        prior = Mock()
        branch = Mock()
        adapter = AgreementContext(prior, branch)
        prior.predict.return_value = np.eye(3, dtype=bool)
        self.assertIs(adapter.predict(None), prior.predict.return_value)
        branch.masks.assert_not_called()
        prior.predict.return_value = np.zeros((3, 3), bool)
        target = np.ones((3, 3), bool)
        branch.masks.return_value = {
            "guard_all": np.eye(3, dtype=bool),
            "guard_tail": target,
        }
        self.assertIs(adapter.predict(None), target)
