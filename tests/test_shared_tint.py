import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_tint import Tint, TintReview, select


class TintTests(unittest.TestCase):
    def test_select_connected_color_only(self):
        m = Tint()
        m.width = 1
        m.limit = np.full(6, 20.0)
        im = np.zeros((10, 20, 3), "B")
        im[:3, :3, 2] = 50
        im[:4, :4, 2] += 15
        im[:, 12:, 2] = 30
        opts = dict(m.options(im))
        self.assertEqual(opts["core"][1].sum(), 9)
        self.assertEqual(opts["broad"][1].sum(), 16)
        self.assertEqual(dict(m.options(np.full_like(im, 100))), {})

    def test_require_large_core_and_moderate_expansion(self):
        for prior, core in [(0, 40), (50, 20), (40, 40), (100, 40)]:
            self.assertIsNone(select(prior, {"core": (10, core), "broad": (2, 80)}))
        self.assertEqual(select(50, {"core": (10, 40), "broad": (2, 80)}), "broad")

    def test_reject_disjoint_edit(self):
        prior = np.zeros((20, 20), bool)
        prior[:5] = True
        obj = SimpleNamespace(predict=lambda im: prior)
        proposed = np.zeros_like(prior)
        proposed[-6:] = True
        model = SimpleNamespace(
            options=lambda im: [("core", (10, proposed)), ("broad", (2, proposed))]
        )
        review = TintReview(obj, model)
        self.assertIs(review.predict(None), prior)
        proposed[:] = proposed[::-1].copy()
        self.assertIs(review.predict(None), proposed)

    def test_replay(self):
        from normal_parts.shared_tint_report import previous, selected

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
                changes,
                [
                    ("screw_bag", "structural_anomalies/057", [5613, 4857, 5070]),
                    ("screw_bag", "structural_anomalies/073", [2663, 2553, 2931]),
                ],
            )
