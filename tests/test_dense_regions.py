import unittest

import numpy as np

from dense_region_audit import audit
from dense_regions import strength, thresholds
from normal_parts.live_evaluate import score


class RegionTest(unittest.TestCase):
    def test_accumulation_is_local(self):
        field = np.array([[5, 0, 0, 4], [0, 6, 0, 0], [0, 0, 0, 3]], "f")
        actual = strength(field, 3)
        np.testing.assert_array_equal(
            actual, [[5, 0, 0, 1], [0, 5, 0, 0], [0, 0, 0, 0]]
        )

    def test_higher_total_can_exceed_taller_isolated_peak(self):
        valid = np.zeros((2, 12, 12), "f")
        valid[0, 2, 2] = 9
        floor, limit = thresholds(valid, 0.99)
        self.assertEqual(limit, 9)
        self.assertFalse((strength(valid[0], floor) > limit).any())
        test = np.zeros_like(valid[0])
        test[2:4, 2:4] = 3
        self.assertEqual((strength(test, floor) > limit).sum(), 4)

    def test_audit_accounts_for_misplaced_and_empty_predictions(self):
        base = {
            "good/0": [0, 0, 0],
            "logical_anomalies/0": [4, 0, 0],
            "logical_anomalies/1": [8, 2, 4],
            "structural_anomalies/0": [5, 1, 1],
        }
        rows = {**base, "logical_anomalies/1": [8, 0, 4]}
        result = {
            g: score(rows, g)
            for g in ("logical_anomalies", "structural_anomalies", "combined")
        }
        result["alerts"] = {k: v for k, v in rows.items() if v[2]}
        log = audit(base, result)["logical_anomalies"]
        self.assertEqual(log["perfect_on_alerted"], 80)
        self.assertEqual(log["worse"], 1)
        result["alerts"]["good/0"] = [0, 0, 2]
        with self.assertRaises(ValueError):
            audit(base, result)
