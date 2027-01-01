import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_ripple import RippleReview, outline, select, spectrum


class RippleTests(unittest.TestCase):
    def test_spectrum_ignores_rotation_and_brightness(self):
        a = np.random.default_rng(42).normal(size=(3, 80, 128)).astype("f")
        np.testing.assert_allclose(
            spectrum(a, (13, 25)), spectrum(np.roll(a, 15, -1) + 1, (13, 25)), atol=1e-6
        )

    def test_need_unfamiliar_smaller_part(self):
        for size, score in [(0, 2), (40, 2), (100, 1)]:
            self.assertIsNone(select(size, {"net": (score, 40)}))
        self.assertEqual(select(100, {"net": (1.1, 40)}), "net")

    def test_need_a_falling_edge(self):
        v = np.zeros((80, 128))
        self.assertIsNone(outline((100, 100), (50, 50), v, 12, (13, 25), 10))

    def test_preserve_disjoint_warning(self):
        prior = np.zeros((20, 20), bool)
        prior[:8] = True
        obj = SimpleNamespace(predict=lambda im: prior)
        proposed = np.zeros_like(prior)
        proposed[-6:] = True
        model = SimpleNamespace(options=lambda im: [("net", (1.1, proposed))])
        review = RippleReview(obj, model)
        self.assertIs(review.predict(None), prior)
        proposed[:] = proposed[::-1].copy()
        self.assertIs(review.predict(None), proposed)

    def test_replay(self):
        from normal_parts.shared_ripple_report import previous, selected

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
                changes, [("screw_bag", "structural_anomalies/072", [984, 772, 856])]
            )
