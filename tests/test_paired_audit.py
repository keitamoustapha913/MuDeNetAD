import json
import tempfile
import unittest
from pathlib import Path

from paired_audit import compare


class PairedAuditTests(unittest.TestCase):
    def test_equal_counts_and_regression(self):
        with tempfile.TemporaryDirectory() as d:
            ref = Path(d) / "ref"
            pair = Path(d) / "pair"
            ref.write_text(
                json.dumps({"products": {"p": {}}})
                + "\np good/0 0 0 0\np logical_anomalies/0 10 5 5\np structural_anomalies/0 4 1 4\n"
            )
            pair.write_text(
                "p good/0 0 0 0 0 0\np logical_anomalies/0 10 5 5 6 10\np structural_anomalies/0 4 1 4 3 4\n"
            )
            result = compare(pair, ref)
            self.assertEqual(result["base_triples_different_from_reference"], 0)
            self.assertEqual(
                result["changes"],
                {"p/logical_anomalies/0": -1, "p/structural_anomalies/0": 1},
            )
            pair.write_text(pair.read_text().splitlines()[0])
            with self.assertRaises(ValueError):
                compare(pair, ref)
