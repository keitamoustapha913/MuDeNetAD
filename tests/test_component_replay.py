import json
import unittest
from pathlib import Path

from normal_parts.component_replay import compare, references
from normal_parts.logical_scan_results import summarize


class ComponentReplayTests(unittest.TestCase):
    def test_require_complete_recount(self):
        with self.assertRaisesRegex(ValueError, "Different image set"):
            compare({"a": [2, 1, 1]}, {"b": [2, 1, 1]})
        with self.assertRaisesRegex(ValueError, "Different prediction counts"):
            compare({"a": [2, 1, 1]}, {"a": [2, 1, 2]})

    def test_full_archive(self):
        root = Path(__file__).resolve().parents[1]
        archive = references(root)
        fresh = json.loads(
            (root / "normal_parts_component_replay_results.json").read_text()
        )
        self.assertEqual(fresh.keys(), archive.keys())
        for product, pairs in archive.items():
            self.assertEqual(fresh[product].keys(), pairs.keys())
            for seed, rows in pairs.items():
                self.assertEqual(
                    fresh[product][seed],
                    {"images": len(rows), "report": summarize(rows)},
                )
        self.assertEqual(len(archive), 5)
        for group in archive.values():
            self.assertEqual(set(group), {"42", "7"})
            self.assertEqual(group["42"].keys(), group["7"].keys())
        self.assertEqual(sum(len(group["42"]) for group in archive.values()), 1568)
