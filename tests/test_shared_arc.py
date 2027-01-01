import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_arc import ArcReview, select


class ArcTests(unittest.TestCase):
    def test_require_contrast_confirmation(self):
        self.assertIsNone(select(0, {"net": (100, 30)}))
        self.assertIsNone(select(0, {"confirmed": (100, 61)}))
        self.assertEqual(select(0, {"confirmed": (100, 30)}), "confirmed")

    def test_preserve_small_or_extensive_warning(self):
        for size in (45, 70, 201):
            self.assertIsNone(select(size, {"confirmed": (100, 35)}))

    def test_replace_broad_mask(self):
        image = np.zeros((10, 10, 3))
        mask = np.eye(10, dtype=bool)
        prior = SimpleNamespace(predict=lambda im: np.ones(im.shape[:2], bool))
        model = SimpleNamespace(options=lambda im: [("confirmed", (100, mask))])
        self.assertIs(ArcReview(prior, model).predict(image), mask)
        self.assertTrue(ArcReview(prior, None).predict(image).all())

    def test_recoveries_and_preservation(self):
        from normal_parts.shared_arc_report import apply, data, report

        for seed in (42, 7):
            b, p, r = data(seed)
            chosen = apply(b, p, r, select)
            changes = [k for k, v in chosen[p].items() if v != b[p][k]]
            self.assertTrue(all(k.startswith("structural_anomalies/") for k in changes))
            self.assertEqual(
                [k[-3:] for k in changes if not b[p][k][1] and chosen[p][k][1]],
                ["017", "023", "029"],
            )
            for name in b.keys() - {p}:
                self.assertEqual(chosen[name], b[name])
            self.assertEqual(report(chosen)["passed"], 14)
