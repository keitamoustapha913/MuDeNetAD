import unittest

from boundary_joint_report import combine, summarize
from normal_parts.live_evaluate import report


class ReportTest(unittest.TestCase):
    def test_weight_images_and_pixels_separately(self):
        rows = [[100, 100, 100, 1, 1, 100, 3, 0], [25, 0, 25, 3, 0, 0, 5, 0]]
        self.assertEqual(combine(rows), (80, 25, 3, 8, 0))

    def test_require_complete_matching_fits(self):
        records = {
            "good/0": [0, 0, 0],
            "logical_anomalies/0": [5, 4, 5],
            "structural_anomalies/0": [10, 10, 10],
        }
        baseline = report({"a": records, "b": records})["products"]
        scores = {
            "logical_anomalies": [5, 4, 5, 1, 1, 80, 1, 0],
            "structural_anomalies": [10, 10, 10, 1, 1, 100, 1, 0],
            "combined": [15, 14, 15, 2, 2, 90, 1, 0],
        }
        variants = dict.fromkeys(("prior", "inventory", "trim95", "whole"), scores)
        a, b = [(7, p, 42, variants) for p in baseline]
        self.assertEqual(
            list(summarize([a, b], baseline))[-1], ("whole", "passed", 4, 6)
        )
        for rows in ([a], [a, a, b], [a, (42, "b", 42, variants)]):
            with self.assertRaises(ValueError):
                list(summarize(rows, baseline))
        scores["logical_anomalies"][1] = 5
        with self.assertRaises(ValueError):
            list(summarize([a, b], baseline))
