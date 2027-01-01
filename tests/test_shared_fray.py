import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_fray import FrayReview, cores, select


class FrayTests(unittest.TestCase):
    def test_require_existing_warning_and_depth(self):
        for size, strength in [(0, 2), (10, 2), (100, 2)]:
            self.assertIsNone(select(size, {"64": (strength, 100)}))
        self.assertIsNone(select(50, {"64": (1.5, 100)}))
        self.assertEqual(select(50, {"64": (1.6, 100)}), "64")

    def test_no_enclosure(self):
        self.assertEqual(list(cores(np.zeros((100, 100, 3), "B"), 5)), [])

    def test_live(self):
        prior = SimpleNamespace(predict=lambda im: np.eye(4, dtype=bool))
        model = SimpleNamespace(options=lambda im: [("64", (2, im))])
        mask = np.ones((4, 4), bool)
        self.assertIs(FrayReview(prior, model).predict(mask), mask)

    def test_replay(self):
        from normal_parts.shared_fray_report import apply, data

        for seed in (42, 7):
            b, p, r = data(seed)
            revised = apply(b, p, r, select)
            changes = [k for k, v in revised[p].items() if v != b[p][k]]
            self.assertEqual(
                changes, ["structural_anomalies/" + k for k in ("000", "003", "007")]
            )
            for k in changes:
                n, h, a = revised[p][k]
                self.assertGreater(h / (n + a), b[p][k][1] / (n + b[p][k][2]))
