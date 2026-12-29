import unittest

import numpy as np

from normal_parts.site_set_completion_check import metrics


class CompletionMetricsTest(unittest.TestCase):
    def setUp(self):
        self.rows = np.array(
            [[[5, 0, 0], [0, 0, 0]], [[10, 10, 10], [0, 10, 0]], [[0, 5, 0], [5, 5, 5]]]
        )
        self.labels = ["good", "logical_anomalies", "structural_anomalies"]

    def test_healthy_penalty_counted_once_and_misses_in_mean(self):
        result = metrics(self.rows, self.labels)
        np.testing.assert_allclose(result["logical_anomalies"][0], [80, 0])
        np.testing.assert_allclose(result["structural_anomalies"][0], [0, 100])
        pooled, mean, hits, alarms = result["combined"]
        np.testing.assert_allclose(pooled, [2000 / 30, 50])
        np.testing.assert_allclose(mean, [50, 50])
        np.testing.assert_array_equal(hits, [1, 1])
        np.testing.assert_array_equal(alarms, [1, 0])

    def test_rejects_missing_class_and_inconsistent_truth(self):
        with self.assertRaises(ValueError):
            metrics(self.rows[:2], self.labels[:2])
        for index, value in [((0, 0, 2), 1), ((2, 0, 1), 10), ((1, 1, 0), -1)]:
            altered = self.rows.copy()
            altered[index] = value
            with self.assertRaises(ValueError):
                metrics(altered, self.labels)
