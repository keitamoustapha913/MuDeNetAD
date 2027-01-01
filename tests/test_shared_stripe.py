import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_stripe import StripeReview, adjust, spec


class StripeTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-100:101, -100:101]
        self.truth = (abs(y) < 13) & (abs(x) < 36)
        self.m = (abs(y) < 17) & (abs(x) < 20)
        z = 100 + np.where(self.truth, 12 * np.cos(x * np.pi / 2), 0)
        self.im = np.repeat(z.astype("B")[:, :, None], 3, axis=2)
        self.model = (np.array([1.5, 2.0, 14.0]), 25.0)

    def test_alignment(self):
        for i in [0, 1]:
            im = np.rot90(self.im, i).copy()
            mask = np.rot90(self.m, i).copy()
            target = np.rot90(self.truth, i)
            dx, dy, _ = spec(im, mask)
            self.assertEqual((abs(dx), abs(dy)), (0, 24) if i else (24, 0))
            out = adjust(im, mask, *self.model)
            self.assertGreater((out & target).sum(), (mask & target).sum())
            self.assertLess((out & ~target).sum(), (mask & ~target).sum())

    def test_contrast_guard(self):
        self.assertIs(adjust(self.im, self.m, self.model[0], 0), self.m)
        flat = np.zeros_like(self.im)
        self.assertIs(adjust(flat, self.m, *self.model), self.m)

    def test_size_guard(self):
        for m in [np.ones_like(self.m), np.zeros_like(self.m)]:
            self.assertIs(adjust(self.im, m, *self.model), m)

    def test_bypass(self):
        prior = SimpleNamespace(predict=lambda im: self.m)
        self.assertIs(StripeReview(prior, None).predict(self.im), self.m)

    def test_strict_audit(self):
        from normal_parts.shared_stripe_audit import audit

        rows = {
            "good/0": [0, 0, 2],
            "structural_anomalies/0": [9, 8, 9],
            "logical_anomalies/0": [100, 100, 100],
        }
        self.assertEqual(audit(rows, "structural_anomalies", 80), (80.0, 1, False))
