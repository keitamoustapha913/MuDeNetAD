import unittest

from normal_parts.five_product_audit import audit, metrics


class AuditTests(unittest.TestCase):
    def test_strict_target_with_good_false_positives(self):
        rows = [("good", (0, 0, 20)), ("logical_anomalies", (100, 80, 80))]
        self.assertEqual(metrics(rows, 80), (80, 16000 / 180, 0, 1, False))

    def test_small_missed_defect(self):
        rows = [
            ("structural_anomalies", (10000, 10000, 10000)),
            ("structural_anomalies", (100, 0, 0)),
        ]
        pooled, mean, misses, alarms, passed = metrics(rows, 85)
        self.assertGreater(pooled, 99)
        self.assertEqual((mean, misses, alarms, passed), (50, 1, 0, True))

    def test_missing_data(self):
        with self.assertRaises(ValueError):
            list(audit({}))
        with self.assertRaises(ValueError):
            metrics([("good", (10, 0, 0))], 80)
