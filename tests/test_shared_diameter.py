import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_diameter import DiameterReview, select


class DiameterTests(unittest.TestCase):
    def test_require_partial_warning(self):
        for size in (0, 40, 90, 110):
            self.assertIsNone(select(size, {"scale": (1, 100)}))
        self.assertEqual(select(70, {"scale": (1, 100)}), "scale")

    def test_disjoint_expansion_rejected(self):
        prior = np.zeros((20, 20), bool)
        prior[:4] = True
        obj = SimpleNamespace(predict=lambda im: prior)
        proposed = np.zeros_like(prior)
        proposed[-6:] = True
        model = SimpleNamespace(options=lambda im: [("scale", (1, proposed))])
        review = DiameterReview(obj, model)
        self.assertIs(review.predict(None), prior)
        proposed[:] = proposed[::-1].copy()
        self.assertIs(review.predict(None), proposed)

    def test_replay(self):
        from normal_parts.shared_diameter_report import previous, selected

        for seed in (42, 7):
            b = previous(seed)
            revised = selected(seed)
            changes = [
                (p, k, v)
                for p, rows in revised.items()
                for k, v in rows.items()
                if v != b[p][k]
            ]
            self.assertEqual(
                changes, [("screw_bag", "structural_anomalies/078", [7656, 7017, 7380])]
            )
