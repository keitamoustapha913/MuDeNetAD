import unittest

import numpy as np

from normal_parts.shared_period import TextureReview, select


class PeriodTests(unittest.TestCase):
    def test_require_corroboration(self):
        opts = {"nearest1": (1.2, 1100)}
        self.assertIsNone(select(0, opts))
        opts["faint1"] = (1.1, 1300)
        self.assertEqual(select(0, opts), "nearest1")
        self.assertIsNone(select(900, opts))
        self.assertIsNone(select(0, {"net1": (10, 900)}))

    def test_ridge_can_expand_short_detection(self):
        class Prior:
            def predict(self, x):
                return x

        class Model:
            def options(self, x):
                yield "ridge1", (2, np.arange(len(x)) < 8)

        review = TextureReview(Prior(), Model())
        self.assertEqual(review.predict(np.arange(16) < 4).sum(), 8)
        self.assertEqual(review.predict(np.arange(16) < 12).sum(), 12)

    def test_deterministic_proposals(self):
        from normal_parts.shared_period_report import apply, data, report

        reference = None
        for seed, hits in [(42, 65), (7, 63)]:
            b, p, rows = data(seed)
            controls = {
                name: {k: v for k, v in opts.items() if not k.startswith("net")}
                for name, (_, opts) in rows.items()
            }
            if reference is not None:
                self.assertEqual(controls, reference)
            reference = controls
            result = apply(b, p, rows, select)
            r = report(result)
            self.assertEqual(r["products"][p]["structural_anomalies"]["overlap"], hits)
            self.assertEqual(r["passed"], 12)
            for name, v in b[p].items():
                if not name.startswith("structural"):
                    self.assertEqual(v, result[p][name])
