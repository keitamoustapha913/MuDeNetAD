import unittest

import numpy as np


class CoverageTests(unittest.TestCase):
    def test_reachable_pixels_include_every_subcomponent(self):
        from normal_parts.cohort_coverage import reach

        labels = np.arange(80).reshape(10, 8) % 8
        weights = np.arange(8.0)
        masks = reach(labels, weights, (39, 32))
        for j, mask in enumerate(masks):
            self.assertTrue(mask[:, 28].all())
            if j:
                self.assertFalse((masks[j - 1] & ~mask).any())
        self.assertTrue(masks[-1].all())

    def test_upper_bound_is_per_photo(self):
        from normal_parts.cohort_coverage import report

        rows = {
            "a": {
                "structural_anomalies/x": [10, 0, 0],
                "structural_anomalies/y": [30, 10, 20],
            }
        }
        data = {
            "a": {
                "images": {
                    "structural_anomalies/x": [10, [0, 5, 10, 10]],
                    "structural_anomalies/y": [30, [30, 30, 30, 30]],
                }
            }
        }
        n, miss, mean = dict(report(data, rows, "structural_anomalies"))["all"]
        self.assertEqual(
            (n, miss, mean), (2, [1, 0, 0, 0], [50.0, 83.33, 100.0, 100.0])
        )
        self.assertEqual(
            dict(report(data, rows, "structural_anomalies", True))["all"][0], 1
        )
        data["a"]["images"]["structural_anomalies/x"][1][-1] = 9
        with self.assertRaises(ValueError):
            list(report(data, rows, "structural_anomalies"))
