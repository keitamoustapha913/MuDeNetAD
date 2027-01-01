import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_remainder import Remainder, RemainderReview


class RemainderTests(unittest.TestCase):
    def test_require_normal_inventory(self):
        image = np.zeros((32, 40, 3), "B")
        image[..., 2] = 255
        model = Remainder()
        model.level = 100
        model.c = SimpleNamespace(
            limit=0.5, radius=8, part=np.ones(image.shape[:2], bool)
        )
        for scores in [[0.9, 0.8], [0.2, 0.1]]:
            model.c.detector = SimpleNamespace(
                locate=lambda _, s=scores: ([8, 24], [8, 24], s)
            )
            masks = list(model.regions(image))
            self.assertEqual(len(masks), 10)
            self.assertFalse(any(m.any() for m in masks))

    def test_preserve_other_routes(self):
        prior = SimpleNamespace(predict=lambda x: x)
        mask = np.eye(2, dtype=bool)
        self.assertIs(RemainderReview(prior, None).predict(mask), mask)

    def test_compare_to_previous(self):
        from normal_parts.shared_remainder_report import (
            apply,
            data,
            metrics,
            report,
            select,
        )

        for seed, score, targets in [(42, 85.081, 14), (7, 84.318, 13)]:
            b, p, r = data(seed)
            chosen = apply(b, p, r, select)
            changes = {k for k, v in chosen[p].items() if v != b[p][k]}
            self.assertEqual(
                changes, {f"structural_anomalies/{i:03}" for i in (8, 16, 17)}
            )
            stats = report(chosen)
            self.assertEqual(stats["passed"], targets)
            self.assertEqual(metrics(stats["products"][p])[3], score)
