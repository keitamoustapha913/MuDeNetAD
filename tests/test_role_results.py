"""Recompute the reported choices using only normal validation errors."""

import json
import unittest
from pathlib import Path

from normal_parts.role_completion_check import summary

ROOT = Path(__file__).resolve().parents[1]


class RoleResultTests(unittest.TestCase):
    def test_selection_and_summary(self):
        data = json.loads(
            (ROOT / "normal_parts_role_completion_results.json").read_text()
        )
        runs = data["runs"]
        self.assertEqual(len(runs), 5)
        for seed in ("42", "7"):
            self.assertEqual(
                sum(records[seed]["deletions"] for records in runs.values()), 3046
            )
            for records in runs.values():
                row = records[seed]
                self.assertEqual(set(row["baseline"]), {seed, "501", "502", "503"})
                for draw, levels in row["baseline"].items():
                    self.assertEqual(set(levels), {"0", "10", "20", "30", "40"})
                    for level, record in levels.items():
                        self.assertEqual(record["deletions"], row["deletions"])
                        for method in ("geometry", "visual"):
                            prior = record["validation"][record["selected"]]
                            use = record["moved"] and row[method]["validation"] < prior
                            self.assertEqual(level in row[method]["switch"][draw], use)
        self.assertEqual(summary(runs, ()), data["original"])
        self.assertEqual(summary(runs), data["fresh"])
        self.assertLess(data["fresh"]["30"]["visual"], data["fresh"]["30"]["geometry"])
        self.assertEqual(data["fresh"]["30"]["worse"], 0)

    def test_camera_shift_covers_the_same_examples(self):
        camera = json.loads(
            (ROOT / "normal_parts_role_camera_results.json").read_text()
        )
        runs = json.loads(
            (ROOT / "normal_parts_role_completion_results.json").read_text()
        )["runs"]
        self.assertEqual(set(camera), set(runs))
        for product, records in camera.items():
            self.assertEqual(set(records), {"42", "7"})
            for seed, r in records.items():
                self.assertEqual(r["deletions"], runs[product][seed]["deletions"])
                self.assertTrue(0 <= r["outside"] <= r["deletions"])
                if r["switch"]:
                    self.assertLess(
                        r["validation"]["visual"], r["validation"]["previous"]
                    )
