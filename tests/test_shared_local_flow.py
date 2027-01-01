import unittest

import numpy as np

from normal_parts.shared_local_flow import context, outline
from normal_parts.shared_local_flow_report import replay


class TestLocalFlow(unittest.TestCase):
    def test_context_matches_flattened_locations(self):
        bank = np.zeros((4, 2, 3, 18), "f")
        bank[:, 1, 0, 0] = 4
        bank[:, 0, 1, 1] = np.arange(4)
        codes = context(bank).numpy()
        self.assertEqual(codes.shape, (6, 36))
        self.assertTrue(np.isfinite(codes).all())
        self.assertEqual(codes[:, 0].argmax(), 3)
        self.assertEqual(codes[:, 19].argmax(), 1)
        np.testing.assert_array_equal(context(bank[::-1]).numpy(), codes)

    def test_outline_keeps_only_peak_component(self):
        field = np.zeros((5, 6), "f")
        field[0, 0] = 9
        field[3, 3:5] = [10, 6]
        mask = outline(field, (10, 12), 0.5)
        self.assertEqual(mask.sum(), 8)
        self.assertTrue(mask[6:8, 6:10].all())

    def test_empty_only_preserves_earlier_predictions(self):
        base = {"p": {"a": [15, 9, 10], "b": [5, 0, 0]}}
        cases = {"p": {"a": [15, {"05": [1, 1]}], "b": [5, {"05": [2, 4]}]}}
        self.assertEqual(
            replay(base, cases, "05")["p"], {"a": [15, 9, 10], "b": [5, 2, 4]}
        )
        self.assertEqual(replay(base, cases, "05", True)["p"]["a"], [15, 1, 1])
        self.assertEqual(base["p"]["b"], [5, 0, 0])

    def test_live_review_preserves_prior_and_requires_support(self):
        from unittest.mock import Mock

        from normal_parts.shared_local_flow import FlowReview

        inspector, flow = Mock(), Mock()
        model = FlowReview(inspector, flow)
        im = np.zeros((40, 40, 3), "B")
        wide = np.ones((40, 40), bool)
        narrow = np.eye(40, dtype=bool)
        inspector.predict.return_value = wide
        self.assertIs(model.predict(im), wide)
        flow.options.assert_not_called()
        inspector.predict.return_value = ~wide
        flow.options.return_value = {"02": wide, "05": narrow}
        self.assertFalse(model.predict(im).any())
        flow.options.return_value["22"] = wide
        self.assertIs(model.predict(im), narrow)
        flow.options.return_value["02"] = narrow
        self.assertFalse(model.predict(im).any())

    def test_two_seed_counts(self):
        from normal_parts.shared_local_flow_report import (
            metrics,
            read,
            report,
            selected,
        )

        for seed, hits, alarms in [(42, 209, 11), (7, 204, 16)]:
            data = read(seed)
            revised = selected(*data)
            for p, r in data[0].items():
                for k, v in r.items():
                    if v[2]:
                        self.assertEqual(revised[p][k], v)
            before = metrics(report(data[0])["all"])
            stats = report(revised)
            after = metrics(stats["all"])
            self.assertEqual(stats["passed"], 10)
            self.assertEqual((after[5], after[-1]), (hits, alarms))
            for i in [3, 4, 6, 7]:
                self.assertGreater(after[i], before[i])
