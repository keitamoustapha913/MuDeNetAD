import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_span_agreement import SpanAgreement, agreement


class SpanAgreementTest(unittest.TestCase):
    def test_only_disconnected_excess_counts(self):
        pair = np.array([[[5, 10], [25, 10]], [[5, 24], [35, 24]]])
        prob = np.zeros((40, 50))
        prob[8:12, 5:25] = 0.75
        prob[22:26, 5:35] = 1
        prob[31:35, 30:35] = 0.9
        prob[3:5, 42:46] = 0.8
        self.assertEqual(agreement(prob, prob.shape, pair).tolist(), [20, 0.75, 1])

    def setUp(self):
        self.prior = np.eye(4, dtype=bool)
        empty = np.zeros_like(self.prior)
        self.masks = {
            "recount": self.prior,
            "raw": empty,
            "matched": empty,
            "missing": empty,
            "envelope": empty,
        }
        self.model = SpanAgreement((20, 30), 10, np.array([0.6, 0.7]))

    def check_review(self):
        return self.model.review(
            None, SimpleNamespace(material=None), self.masks, self.prior
        )

    @patch("normal_parts.site_span_agreement.measure")
    def test_requires_support_for_both_and_no_excess(self, measure):
        for row in (None, [11, 1, 1], [1, 0.5, 1], [0, 1, 0.65]):
            measure.return_value = None if row is None else np.array(row)
            self.assertIs(self.check_review(), self.prior)
        measure.return_value = np.array([10, 0.6, 0.7])
        self.assertFalse(self.check_review().any())
        self.assertTrue(self.prior.any())

    def test_other_warnings_do_not_enter_review(self):
        for name in ("raw", "matched", "envelope", "recount"):
            with (
                self.subTest(name=name),
                patch.dict(self.masks, {name: self.prior.copy()}),
            ):
                self.assertIs(self.check_review(), self.prior)

    def test_no_span_model(self):
        self.assertIsNone(SpanAgreement.learn(None, [], []))
