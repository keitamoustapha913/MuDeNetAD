import unittest

from normal_parts.repair_audit import change


class TestPairedAudit(unittest.TestCase):
    def setUp(self):
        self.rows = {
            "good/1": [0, 0, 0],
            "structural_anomalies/1": [10, 0, 0],
            "structural_anomalies/2": [20, 20, 20],
        }

    def test_paired_resampling(self):
        result = change(self.rows, self.rows, draws=50)
        self.assertEqual(result["pooled_change_points"], [0, 0])
        self.assertEqual(result["mean_change_points"], [0, 0])

    def test_report_individual_recoveries_and_losses(self):
        new = {
            **self.rows,
            "structural_anomalies/1": [10, 2, 2],
            "structural_anomalies/2": [20, 0, 0],
        }
        result = change(self.rows, new, draws=50)
        self.assertEqual(result["recovered"], 1)
        self.assertEqual(result["lost"], 1)

    def test_reject_different_ground_truth(self):
        with self.assertRaises(ValueError):
            change(self.rows, {**self.rows, "structural_anomalies/1": [11, 0, 0]})
