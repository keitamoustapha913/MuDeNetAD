import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_rerank import RerankReview, select


class RerankTests(unittest.TestCase):
    def test_fill_only_with_confident_agreement(self):
        opts = {"netoutline": (1.0, 87), "agreeoutline": (0.9, 87)}
        self.assertIsNone(select(0, opts))
        opts["agreeoutline"] = (0.91, 87)
        self.assertEqual(select(0, opts), "agreeoutline")
        self.assertIsNone(select(87, opts))

    def test_clear_requires_exact_previous_mask(self):
        mask = np.eye(5, dtype=bool)
        model = SimpleNamespace(options=lambda _: [("netclear", (1.0, mask))])
        review = RerankReview(SimpleNamespace(predict=lambda x: x), model)
        self.assertFalse(review.predict(mask).any())
        shifted = np.fliplr(mask)
        self.assertIs(review.predict(shifted), shifted)

    def test_recovered_cases(self):
        from normal_parts.shared_rerank_report import data, metrics, report, revise

        for seed, hits, alarms in [(42, 111, 3), (7, 112, 5)]:
            b, p, r = data(seed)
            chosen = revise(b, p, r)
            stats = report(chosen)
            self.assertEqual(stats["passed"], 14)
            scores = metrics(stats["products"][p])
            self.assertEqual(scores[2], hits)
            self.assertEqual(scores[-1], alarms)
            for k, v in chosen[p].items():
                if k == "good/083":
                    self.assertEqual(v, [0, 0, 0])
                elif v != b[p][k]:
                    self.assertTrue(k.startswith("logical"))
                    self.assertEqual(b[p][k][2], 0)
                    self.assertGreater(v[1], 0)
