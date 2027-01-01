import unittest
from unittest.mock import Mock

import numpy as np

from localization_metrics import histograms, summarize
from normal_parts.live_evaluate import report
from surface_joint import SurfaceJoint
from surface_joint_report import checked


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((8, 8, 3), "B")
        self.empty = np.zeros((8, 8), bool)
        self.mark = np.eye(8, dtype=bool)

    def test_conflict_after_outline_bypasses_surface(self):
        joint, conflict, surface = Mock(), Mock(), Mock()
        joint.predict.return_value = self.mark.T
        corrected = np.flipud(self.mark)
        conflict.predict.return_value = corrected
        model = SurfaceJoint(joint, conflict, surface)
        self.assertIs(model.predict(self.image, self.mark), corrected)
        self.assertIs(conflict.predict.call_args.args[1], joint.predict.return_value)
        surface.predict.assert_not_called()

    def test_empty_goes_to_available_surface_only(self):
        joint, conflict, surface = Mock(), Mock(), Mock()
        joint.predict.return_value = self.empty
        surface.predict.return_value = self.mark
        model = SurfaceJoint(joint, conflict, surface)
        self.assertIs(model.predict(self.image, self.empty), self.mark)
        conflict.predict.assert_not_called()
        model.surface = None
        self.assertIs(model.predict(self.image, self.empty), self.empty)

    def test_histogram_and_counts_agree(self):
        prior = {
            "good/0": [0, 0, 0],
            "logical_anomalies/0": [8, 8, 8],
            "structural_anomalies/0": [8, 0, 0],
        }
        base = report({"demo": prior})["all"]
        expected = {
            k: [
                g[field]
                for field in (
                    "actual_pixels",
                    "correct_pixels",
                    "predicted_pixels",
                    "count",
                    "overlap",
                    "mean",
                    "healthy",
                    "healthy_alarms",
                )
            ]
            for k, g in base.items()
        }
        masks = {
            "good": self.empty,
            "logical_anomalies": self.mark,
            "structural_anomalies": self.mark,
        }
        stats = summarize(
            {k: [histograms(m.astype("B") * 255, m)] for k, m in masks.items()}
        )
        added = {"structural_anomalies/0": [8, 8, 8]}
        row = ["demo", 42, 3, [7, 42], {}, added, stats]
        self.assertEqual(checked(row, prior, expected), prior | added)
        with self.assertRaises(ValueError):
            checked([*row[:3], [], *row[4:]], prior, expected)
        with self.assertRaises(ValueError):
            checked([*row[:4], added, added, stats], prior, expected)
        stats["combined"]["precision"] = 0.9
        with self.assertRaises(ValueError):
            checked(row, prior, expected)

    def test_shortfall_partitions_dice_and_pixel_errors(self):
        from surface_joint_report import shortfall

        cases = {
            "physical/0": [8, 0, 2],
            "physical/1": [6, 2, 4],
            "physical/2": [6, 3, 6],
            "good/0": [0, 0, 0],
        }
        buckets = shortfall(cases, "physical")
        self.assertEqual([r[:2] for r in buckets], [(1, 10), (1, 6), (1, 6)])
        self.assertAlmostEqual(sum(r[2] for r in buckets), 70, places=4)
