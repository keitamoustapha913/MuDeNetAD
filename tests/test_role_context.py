import unittest

import numpy as np
import torch

from normal_parts.role_context import pairs, proposals, regressor
from normal_parts.role_context_results import delta


class ContextTest(unittest.TestCase):
    def test_target_excluded_and_remaining_order_irrelevant(self):
        a = np.arange(48, dtype="f").reshape(4, 3, 2, 2)
        x, y = pairs(a, 1)
        a[:, 1] = 0
        np.testing.assert_array_equal(x, pairs(a[:, ::-1], 1)[0])
        self.assertFalse(y.any())

    def test_half_gain_keeps_control(self):
        fallback = np.eye(2)
        options = proposals(None, [(None, None, 0.5)], None, None, 0, None, fallback)
        for option in options:
            self.assertIs(option, fallback)

    def test_learns_partner_and_preserves_rng(self):
        x = np.random.default_rng(7).random((100, 4, 4), dtype=np.float32)
        y = 1 - x
        state = torch.get_rng_state()

        def fit():
            return regressor((x[:80], y[:80]), (x[80:], y[80:]), 7)

        pred, mean, gain = fit()
        self.assertGreater(gain, 0.5)
        np.testing.assert_allclose(mean, y[:80].mean(0), atol=1e-6)
        np.testing.assert_array_equal(pred(x), fit()[0](x))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_change_requires_validation_and_same_decision(self):
        def row(names):
            return {
                "p": {
                    "limits": dict.fromkeys(names, 0.2),
                    "images": {"i": [10, {n: [5, 9, 0.1] for n in names}]},
                }
            }

        old = row(["nearest_travel"])
        new = row(["nearest_travel", "mean_field", "context_field"])
        new["p"]["explained"] = [0.7]
        change = new["p"]["images"]["i"][1]["context_field"]
        change[0] = 6
        self.assertEqual(delta(new, old)["p"]["changes"]["i"], [[5, 9], [6, 9]])
        change[2] = 0.3
        with self.assertRaises(ValueError):
            delta(new, old)
        change[2] = 0.1
        new["p"]["explained"] = [0.3]
        with self.assertRaises(ValueError):
            delta(new, old)
