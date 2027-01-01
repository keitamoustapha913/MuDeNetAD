import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.shared_assortment import AssortmentReview, SetNet, clear


class AssortmentTests(unittest.TestCase):
    def test_invariant_to_order(self):
        net = SetNet(6)
        x = torch.randn(5, 3, 6)
        torch.testing.assert_close(net(x), net(x[:, [2, 0, 1]]))

    def test_preserve_equal_area_at_other_location(self):
        prior = SimpleNamespace(predict=lambda x: x)
        mask = np.eye(4, dtype=bool)
        model = SimpleNamespace(
            mask=mask,
            options=lambda _: [
                ("net", (0.5, mask)),
                ("joint", (0.5, mask)),
                ("independent", (0.5, mask)),
            ],
        )
        review = AssortmentReview(prior, model)
        self.assertFalse(review.predict(mask).any())
        other = np.fliplr(mask)
        self.assertIs(review.predict(other), other)

    def test_absence_of_evidence_preserves_warning(self):
        self.assertFalse(clear(80, {}))
        self.assertFalse(clear(80, {"net": (1.05, 80)}))
        self.assertFalse(clear(80, {"net": (0.2, 79)}))

    def test_set_reasoning_preserves_logical_cases(self):
        from normal_parts.shared_assortment_report import data, metrics, report, revise

        for seed in (42, 7):
            b, p, r = data(seed)
            chosen = revise(b, p, r)
            self.assertEqual(
                [k for k, v in chosen[p].items() if v != b[p][k]], ["good/044"]
            )
            self.assertEqual(chosen[p]["good/044"], [0, 0, 0])
            self.assertEqual(report(chosen)["passed"], 14)
            separate = revise(b, p, r, "independent")
            for case in ("053", "057", "063"):
                key = "logical_anomalies/" + case
                self.assertEqual(separate[p][key][2], 0)
                self.assertGreater(chosen[p][key][1], 0)
            self.assertLess(metrics(report(separate)["products"][p])[0], 80)
