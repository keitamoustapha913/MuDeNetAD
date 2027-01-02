import unittest

import numpy as np
import torch

from normal_parts.shared_dense_repaint import connected, features, fit, options, support
from normal_parts.shared_dense_repaint_report import review, summarize


class RepaintTests(unittest.TestCase):
    def test_support(self):
        image = np.zeros((24, 32), "f")
        image[10, 12] = 81
        a, b = support(image)
        self.assertAlmostEqual(a[10, 12], 9)
        self.assertAlmostEqual(b[10, 12], 1)
        self.assertEqual(a[13, 12], 0)
        self.assertEqual(b[13, 12], 1)

    def test_connected_only(self):
        field = np.zeros((20, 30), bool)
        field[2:10, 2:10] = True
        field[2:10, 20:29] = True
        hot = np.zeros_like(field)
        hot[4, 6] = hot[19, 25] = True
        out = connected(field, hot)
        self.assertEqual(out.sum(), 64)
        self.assertFalse(out[4, 25])
        self.assertFalse(out[19, 25])

    def test_feature_order(self):
        x = np.ones((3, 8, 8), "f")
        x[1] *= 2
        x[2] *= 3
        f = features(x)
        self.assertEqual(f.shape, (8, 8, 9))
        np.testing.assert_allclose(f[0, 0], np.tile(np.log1p([1, 2, 3]), 3), rtol=1e-6)

    def test_normal(self):
        ref = np.zeros((3, 64**3), "f")
        im = np.zeros((24, 40, 3), "B")
        preds = options(ref, [0, 0], im, {"network": None})
        self.assertFalse(any(m.any() for m in preds.values()))

    def test_training_repeatable(self):
        rows = np.random.default_rng(42).random((128, 10))
        state = torch.get_rng_state()
        a, b = [fit(rows, 42, steps=2) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))

    def test_overlap_policy(self):
        old = np.array([True, True, False, False])
        part = np.array([True, False, False, False])
        self.assertIs(review(old, part), part)
        self.assertIs(review(old, old & False), old)
        self.assertTrue(review(old, ~old).all())

    def test_pooled_includes_healthy(self):
        rows = [
            ("good", 0, 0, 10),
            ("logical_anomalies", 5, 5, 5),
            ("structural_anomalies", 0, 5, 0),
        ]
        result = summarize(rows, "logical_anomalies")
        self.assertEqual(result, "hits 1 alarms 1 mean 100.000 pooled 50.000")

    def test_tiny_replacement_rejected_before_expansion(self):
        old = np.ones((7, 7), bool)
        new = np.zeros_like(old)
        new[2:5, 2:5] = True
        self.assertIs(review(old, new, True), old)

    def test_expand_by_one(self):
        new = np.zeros((9, 9), bool)
        new[4, 4] = True
        out = review(np.zeros_like(new), new, True)
        self.assertEqual(out.sum(), 5)
        self.assertTrue(out[3, 4])
        self.assertFalse(out[3, 3])
