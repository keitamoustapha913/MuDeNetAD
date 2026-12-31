import unittest

from normal_parts.live_evaluate import report


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.rows = {
            "good/0": [0, 0, 0],
            "logical_anomalies/0": [10, 8, 10],
            "structural_anomalies/0": [20, 17, 20],
        }

    def test_strict_targets_count_products_only(self):
        summary = report({"a": self.rows, "b": self.rows})
        self.assertEqual((summary["passed"], summary["targets"]), (2, 6))
        self.assertEqual(summary["all"]["combined"]["correct_pixels"], 50)

    def test_healthy_alarms_count_once_per_pool(self):
        self.rows["good/0"] = [0, 0, 10]
        result = report({"a": self.rows})["all"]
        self.assertEqual(result["combined"]["predicted_pixels"], 40)
        self.assertEqual(result["logical_anomalies"]["predicted_pixels"], 20)
        self.assertEqual(result["combined"]["healthy_alarms"], 1)
        self.assertAlmostEqual(result["combined"]["mean"], 82.5)

    def test_missed_small_defect_reduces_mean(self):
        self.rows["logical_anomalies/1"] = [1, 0, 0]
        scores = report({"a": self.rows})["all"]["logical_anomalies"]
        self.assertEqual(scores["mean"], 40)
        self.assertEqual(scores["overlap"], 1)
        self.assertAlmostEqual(scores["pooled"], 1600 / 21)

    def test_require_complete_groups(self):
        del self.rows["structural_anomalies/0"]
        with self.assertRaises(ValueError):
            report({"a": self.rows})
