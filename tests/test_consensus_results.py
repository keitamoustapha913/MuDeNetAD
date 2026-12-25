import json
import unittest
from pathlib import Path

from normal_parts.audit import GOALS
from normal_parts.consensus_results import compare, expected


class RefitTests(unittest.TestCase):
    def test_strict_comparison(self):
        rows = {
            "good/0": [0, 0, 0],
            "logical_anomalies/0": [9, 8, 11],
            "structural_anomalies/0": [10, 7, 9],
        }
        for candidate in (
            {"active": True, "images": rows},
            {"active": False, "images": dict(list(rows.items())[1:])},
            {"active": False, "images": rows | {"good/0": [0, 0, 1]}},
            {"active": False, "images": rows | {"good/0": [0, 0, False]}},
        ):
            with self.assertRaises(ValueError):
                compare(candidate, rows, False)
        direct = compare({"active": False, "images": rows}, rows, False)
        reverse = compare(
            {"active": False, "images": dict(reversed(rows.items()))}, rows, False
        )
        self.assertEqual(direct["counts_sha256"], reverse["counts_sha256"])

    def test_fresh_results(self):
        root = Path(__file__).resolve().parents[1]
        rows, active = expected(root)
        results = json.loads((root / "normal_parts_consensus_results.json").read_text())
        self.assertEqual(set(rows), set(results))
        self.assertEqual(len(results), 5)
        for seed in ("42", "7"):
            self.assertEqual(sum(r[seed]["size"] for r in results.values()), 1568)
            for name, runs in results.items():
                measured = runs[seed]
                data = {"active": measured["active"], "images": rows[name][seed]}
                self.assertEqual(
                    measured, compare(data, rows[name][seed], name in active)
                )
                for metric, target in GOALS.items():
                    self.assertGreater(measured["report"][metric]["dice"], target * 100)
