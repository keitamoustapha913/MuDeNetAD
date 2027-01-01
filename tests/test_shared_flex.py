import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_flex import FlexReview, select


class FlexTests(unittest.TestCase):
    def test_require_exposed_gap(self):
        opts = {"broken": (100, 30)}
        self.assertIsNone(select(0, opts))
        self.assertEqual(select(0, opts, "unfiltered"), "broken")
        opts["exposed"] = (100, 30)
        self.assertEqual(select(0, opts), "exposed")
        self.assertIsNone(select(5, opts))

    def test_preserve_extensive_warnings(self):
        opts = {"wide": (100, 100), "partial": (100, 30)}
        self.assertEqual(select(0, opts), "partial")
        self.assertEqual(select(10, opts), "wide")
        self.assertIsNone(select(60, opts))

    def test_live(self):
        prior = SimpleNamespace(predict=lambda im: np.zeros_like(im))
        model = SimpleNamespace(options=lambda im: [("partial", (30, im))])
        mask = np.eye(2, dtype=bool)
        self.assertIs(FlexReview(prior, model).predict(mask), mask)

    def test_replay(self):
        from normal_parts.shared_flex_report import apply, data

        for seed in (42, 7):
            b, p, r = data(seed)
            revised = apply(b, p, r, select)
            changes = [k for k, v in revised[p].items() if v != b[p][k]]
            self.assertEqual(
                changes,
                [
                    "structural_anomalies/" + k
                    for k in ("016", "033", "038", "039", "052")
                ],
            )
            self.assertEqual(sum(not b[p][k][1] for k in changes), 4)
            for k in changes:
                n, h, a = revised[p][k]
                self.assertGreater(h / (n + a), b[p][k][1] / (n + b[p][k][2]))
