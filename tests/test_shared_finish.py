import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_finish import FinishReview, features, outline, select


class FinishTests(unittest.TestCase):
    def test_require_support_for_neural_alarm(self):
        self.assertIsNone(select(0, {"net0": (0.69, 20)}))
        self.assertEqual(select(0, {"net0": (0.71, 20)}), "net0")
        self.assertEqual(
            select(0, {"distance0": (1.1, 10), "net0": (0.9, 20)}), "distance0"
        )

    def test_preserve_existing(self):
        a = np.eye(2, dtype=bool)
        self.assertIs(
            FinishReview(SimpleNamespace(predict=lambda x: x), object()).predict(a), a
        )

    def test_localize_connected_peak(self):
        y, x = np.mgrid[:33, :100]
        z = np.zeros(100)
        z[10:20] = 2
        z[65:75] = 1
        mask = outline(y.shape, np.stack([x, y], 2), z, 0.4, 17)
        self.assertTrue(mask[16, 12])
        self.assertFalse(mask[16, 65])
        self.assertFalse(mask[0, 12])

    def test_constant_surface(self):
        a = features(np.full((33, 60, 3), 128, "f"), 17)
        np.testing.assert_allclose(a[:, 0], 128)
        np.testing.assert_allclose(a[:, 1:], 0)

    def test_recoveries(self):
        from normal_parts.shared_finish_report import apply, data

        for seed, ids in [(42, ["022", "031"]), (7, ["020", "022", "031", "035"])]:
            b, p, r = data(seed)
            revised = apply(b, p, r, select)
            changes = [k for k, v in revised[p].items() if v != b[p][k]]
            self.assertEqual(changes, ["structural_anomalies/" + i for i in ids])
            for k in changes:
                self.assertEqual(b[p][k][2], 0)
                self.assertGreater(revised[p][k][1], 0)
