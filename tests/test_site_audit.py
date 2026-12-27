import unittest

from normal_parts.site_audit import sensitivity, verify


class AuditTest(unittest.TestCase):
    def test_inconsistent_union(self):
        with self.assertRaises(ValueError):
            verify({"x": [90, 1, 20]}, {"x": (90, 100)})
        with self.assertRaises(ValueError):
            verify({"x": [90, 85, 90]}, {"x": (89, 100)})
        verify({"x": [90, 85, 90]}, {"x": (90, 100)})

    def test_removal_and_strict_threshold(self):
        d = {
            "logical_anomalies/a": [100, 100, 100],
            "logical_anomalies/b": [10, 8, 10],
            "structural_anomalies/c": [10, 0, 10],
            "good/d": [0, 0, 0],
        }
        overall, minimum, failures = sensitivity(d, "logical_anomalies", 80)
        self.assertAlmostEqual(overall, 200 * 108 / 220)
        self.assertEqual(minimum, 80)
        self.assertEqual(failures, 1)

    def test_normal_alarms_are_in_denominator(self):
        d = {"good/a": [0, 0, 20], "structural_anomalies/b": [20, 20, 20]}
        self.assertAlmostEqual(sensitivity(d, "structural_anomalies", 85)[0], 200 / 3)
