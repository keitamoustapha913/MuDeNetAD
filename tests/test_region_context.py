import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.region_context import RegionContext, agreement, residual
from normal_parts.region_context_results import METHODS, audit, verify


class TestRegionContext(unittest.TestCase):
    def test_reversal_requires_same_region(self):
        old = np.eye(10, dtype=bool)
        new = np.roll(old, 3, axis=1)
        masks = {"prior": old, "resolved": new}
        model = Mock()
        model.labels = np.array([[0, 1], [0, 1]])
        model.limits = np.ones((2, 3))
        scores = np.array([[[3.0, 2, 0], [1.0, 1, 2]], [[0.0, 0, 0], [0.0, 0, 0]]])
        model.fields.return_value = scores
        self.assertIs(agreement(model, None, masks), old)
        scores[1, 0, 2] = 2
        self.assertIs(agreement(model, None, masks), new)
        masks["prior"] = np.zeros_like(old)
        self.assertIs(agreement(model, None, masks), new)

    def test_network_sees_only_geometry_and_type(self):
        net = Mock(return_value=torch.zeros(2, 6))
        values = torch.arange(20).float().view(2, 10)
        errors, _ = residual(net, values)
        torch.testing.assert_close(net.call_args.args[0], values[:, :7])
        torch.testing.assert_close(errors, values[:, 7:])

    def test_other_routes_unchanged(self):
        prior = Mock()
        old = np.eye(4, dtype=bool)
        prior.masks.return_value = {"resolved": old}
        self.assertIs(RegionContext(prior, None).predict(None), old)

    def test_reject_shrinking_prediction(self):
        row = {key: [8, 2, 4] for key in METHODS}
        row["joined"] = [8, 1, 7]
        with self.assertRaisesRegex(ValueError, "removed"):
            audit(
                {"images": {"a": row}, "limits": [1] * 6},
                {"images": {"a": {"resolved": row["prior"], "prior": row["prior"]}}},
            )

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_region_context_results.json").read_text()
        )
        reports = verify(runs, root)["breakfast_box"]
        self.assertEqual(set(reports), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs["breakfast_box"][seed]["images"]), 275)
            for metric in ("logical_anomalies", "combined", "structural_anomalies"):
                self.assertTrue(report["joined"][metric]["passed"])
            for metric in ("mean", "dice"):
                self.assertGreater(
                    report["joined"]["structural_anomalies"][metric],
                    report["prior"]["structural_anomalies"][metric],
                )
            self.assertLess(
                report["joined"]["structural_anomalies"]["misses"],
                report["prior"]["structural_anomalies"]["misses"],
            )
            self.assertEqual(report["joined"]["clean"], report["prior"]["clean"])
