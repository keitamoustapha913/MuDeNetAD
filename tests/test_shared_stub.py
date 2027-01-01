import unittest

import numpy as np

from normal_parts.shared_stub import box, periodic, select


class StubTests(unittest.TestCase):
    def test_require_strong_repetition_and_small_prior(self):
        self.assertIsNone(select(0, {"learned": (0.8, 100)}))
        self.assertIsNone(select(60, {"learned": (1.2, 100)}))
        self.assertEqual(select(59, {"learned": (0.85, 100)}), "learned")
        self.assertIsNone(select(59, {"learned": (0.85, 100)}, "strict"))

    def test_direction(self):
        part = (0, 30, 10, np.array([50, 50]), np.array([0, 1]), None)
        m = box((100, 100), part, -30, -15, 10)
        self.assertTrue(m[25, 50])
        self.assertFalse(m[75, 50])

    def test_frequency_ignores_constant(self):
        a = np.full((35, 100), 140.0)
        self.assertEqual(periodic(a, 17), 0)
        a[:, ::4] += 16
        self.assertGreater(periodic(a, 17), 3)

    def test_recoveries(self):
        from normal_parts.shared_stub_report import apply, data

        for seed in (42, 7):
            b, p, r = data(seed)
            revised = apply(b, p, r, select)
            changes = [k for k, v in revised[p].items() if v != b[p][k]]
            self.assertEqual(
                changes,
                ["logical_anomalies/099"]
                + ["structural_anomalies/" + k for k in ("024", "037", "065")],
            )
            for k in changes:
                self.assertGreater(revised[p][k][1], b[p][k][1])
