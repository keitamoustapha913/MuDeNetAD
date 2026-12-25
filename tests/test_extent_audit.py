import unittest
from pathlib import Path

from normal_parts.extent_audit import baseline, contribution
from normal_parts.logical_scan_results import summarize


class ExtentAuditTests(unittest.TestCase):
    def test_partition(self):
        rows = {
            f"structural_anomalies/{i}": v
            for i, v in enumerate(
                [[8, 0, 0], [8, 0, 4], [8, 3, 4], [8, 5, 8], [8, 5, 10]]
            )
        }
        rows["good/001"] = [0, 0, 5]
        data = contribution(rows)
        self.assertEqual([v["images"] for v in data.values()], [1] * 5)
        self.assertEqual(data["smaller"], {"images": 1, "fp": 1, "fn": 5, "loss": 0.5})
        self.assertEqual(data["disjoint"]["loss"], 1.0)

    def test_archive_reconstructs_defect_counts_and_mean(self):
        root = Path(__file__).resolve().parents[1]
        for pairs in baseline(root).values():
            for rows in pairs.values():
                metrics = summarize(rows)["structural_anomalies"]
                parts = contribution(rows)
                self.assertEqual(
                    sum(p["images"] for p in parts.values()), metrics["defects"]
                )
                self.assertEqual(
                    parts["empty"]["images"] + parts["disjoint"]["images"],
                    metrics["misses"],
                )
                self.assertAlmostEqual(
                    100
                    * (1 - sum(p["loss"] for p in parts.values()) / metrics["defects"]),
                    metrics["mean"],
                )
