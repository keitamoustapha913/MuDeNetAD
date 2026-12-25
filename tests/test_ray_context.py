import unittest

import torch

from normal_parts.ray_context import compare, inputs, supported
from normal_parts.ray_context_results import replay


class ContextTest(unittest.TestCase):
    def test_hidden_sign_cannot_leak(self):
        x = torch.randn(1, 3, 2)
        y = torch.tensor([[1.0, 0.0, 1.0]])
        a = inputs(x, y, True)
        y[0, 0] = 0
        b = inputs(x, y, True)
        torch.testing.assert_close(a[:, 0], b[:, 0])
        self.assertEqual(b[0, 1, 2], 1)
        torch.testing.assert_close(inputs(x.flip(1), y.flip(1), True), b.flip(1))

    def test_unordered_complements_generalize(self):
        x = torch.zeros(20, 2, 2)
        y = torch.tensor([[1.0, 0.0], [0.0, 1.0]] * 10)
        for losses in compare((x, y), (x, 1 - y), 7, steps=50):
            self.assertTrue(supported(losses))
        self.assertFalse(supported([[1.0, 1.0], [1.0, 1.0]]))
        self.assertFalse(supported([[1.0, 1.0], [0.0, 1.0]]))

    def test_replay_checks_refit_and_fallback(self):
        rows = {
            "good/0": [0, {"learned": [2, 0, 5]}],
            "logical_anomalies/0": [10, {"learned": [1, 0, 0]}],
            "structural_anomalies/0": [10, {"learned": [1, 0, 0]}],
        }
        base = {
            "count": 2,
            "images": rows,
            "evidence": {"learned": {"target": 1, "agreement": 1.0}},
        }
        record = {
            "brier": [[0.25, 0.25], [0.25, 0.25]],
            "losses": [[1.0, 1.0], [1.0, 1.0]],
            "target": 1,
            "counts": [1, 1],
            "fixed": True,
            "images": {"logical_anomalies/0": [10, 10, 10]},
        }
        scores = replay(record, base)["scores"]
        self.assertEqual(scores["choice"]["logical_anomalies"]["dice"], 100)
        self.assertEqual(scores["choice"]["clean"], 0)
        record["brier"][1] = [0.1, 0.1]
        scores = replay(record, base)["scores"]
        self.assertEqual(scores["choice"], scores["rays"])
        self.assertEqual(scores["log"], scores["spatial"])
        self.assertEqual(scores["fixed_first"], scores["spatial"])
        record["counts"][0] = 2
        with self.assertRaises(ValueError):
            replay(record, base)
