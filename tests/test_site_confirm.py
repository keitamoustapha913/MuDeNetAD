import unittest

import numpy as np

from normal_parts.site_confirm import action, confirmed, measure
from normal_parts.site_confirm_results import apply


class ConfirmTest(unittest.TestCase):
    def test_complementary_halves(self):
        rng = np.random.default_rng(42)

        def make(n):
            x = rng.normal(size=(n, 1, 1, 3))
            sign = np.where(np.arange(6) < 3, 1, -1)[None, None, :, None]
            return (x * sign + rng.normal(0, 0.1, (n, 6, 6, 3))).astype("f")

        train = make(256)
        q = make(120)
        # Reversing the second half preserves its marginal distribution.
        # It breaks the relationship between the halves.
        q[60:, :, 3:] *= -1
        for seed in (42, 7):
            gain, v = measure(train, q, np.ones((6, 6), bool), 60, seed)
            j = gain.argmax()
            self.assertGreater(gain[j], 10)
            self.assertGreater(np.median(v[:, j]), 5)

    def test_confirmation_abstains_without_reliable_property(self):
        records = {s: [([1, 1], [[1, 1], [0, 2]])] for s in ("42", "7")}
        np.testing.assert_array_equal(confirmed(records), [True, True])
        records["7"] = [([1, 2], [[3, 1], [0, 2]])]
        np.testing.assert_array_equal(confirmed(records), [False, True])

    def test_disagreeing_signals(self):
        self.assertEqual(action(100, 50, False, 0.9, [1, 1]), "clear")
        self.assertEqual(action(100, 50, False, 0.9, [5, 6]), "replace")
        for size, high, local, p in (
            (49, False, 0.9, [1, 1]),
            (100, True, 0.9, [1, 1]),
            (100, False, 1.1, [1, 1]),
            (100, False, 0.9, [1, 5]),
        ):
            self.assertEqual(action(size, 50, high, local, p), "keep")
        with self.assertRaises(ValueError):
            action(1, 1, True, 0.9, [1, 1], "other")

    def test_alignment(self):
        with self.assertRaises(ValueError):
            apply({"n": {}}, [{}, {}, {}, {}], "7")
