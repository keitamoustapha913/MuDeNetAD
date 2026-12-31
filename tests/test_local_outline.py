import unittest

import numpy as np

from local_outline import LocalOutline, calibrate, outline


class OutlineTests(unittest.TestCase):
    def test_holdout_tied_and_unique_peaks(self):
        maps = np.zeros((4, 9, 9), dtype="f")
        maps[:, 2, 2] = [20, 40, 40, 80]
        maps[:, 7, 7] = [10, 10, 10, 10]
        scale, limit = calibrate(maps)
        np.testing.assert_allclose(scale[[2, 4, 7], [2, 4, 7]], [100, 100, 30])
        self.assertAlmostEqual(
            limit, 2 * np.quantile([1 / 3, 0.4, 0.4, 80 / 60], 0.95), places=5
        )

    def test_keep_only_component_at_relative_peak(self):
        q = np.zeros((10, 10), "f")
        q[1:4, 1:4] = 25
        q[2, 2] = 100
        q[6:, 6:] = 200
        scale = np.ones_like(q)
        scale[6:, 6:] = 10
        self.assertFalse(outline(q, scale, 100, q.shape).any())
        np.testing.assert_array_equal(
            outline(q, scale, 50, q.shape), (q > 0) & (q <= 100)
        )

    def test_uniform_normal_train_and_insert(self):
        normal = np.full((64, 80, 3), 120, "uint8")
        model = LocalOutline([normal] * 3, [normal] * 3)
        self.assertFalse(model.predict(normal).any())
        damaged = normal.copy()
        damaged[20:40, 40:60] = 0
        pred = model.predict(damaged)
        self.assertEqual(pred.shape, normal.shape[:2])
        self.assertTrue(pred[30, 50])
        self.assertFalse(pred[0, 0])

    def test_confirmation_does_not_replace_existing_prediction(self):
        from local_outline_audit import compare

        base = {
            "good/0": [0, 0, 0],
            "structural_anomalies/0": [5, 0, 1],
            "structural_anomalies/1": [4, 0, 0],
        }
        fine = {
            "good/0": [0, 0, 2],
            "structural_anomalies/0": [5, 4, 4],
            "structural_anomalies/1": [4, 4, 4],
        }
        pairs = {
            i: {"local_first": {"alerts": a}}
            for i, a in enumerate(
                [fine, {"structural_anomalies/0": fine["structural_anomalies/0"]}]
            )
        }
        summary = compare(base, fine, pairs)
        self.assertEqual(summary[1]["healthy"], 1)
        self.assertEqual(summary[2]["recovered"], ["structural_anomalies/0"])
        self.assertEqual(summary[2]["fallback_changes"], [])
        with self.assertRaises(ValueError):
            compare(base, {}, pairs)
