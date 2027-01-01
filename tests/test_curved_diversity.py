import unittest
from copy import deepcopy

from curved_diversity import verify_draws
from curved_diversity_audit import compare


class TestDiversity(unittest.TestCase):
    def test_expanded_sampling_retains_underlying_crops(self):
        self.assertEqual(verify_draws(11, 4, 31), 44)
        with self.assertRaises(ValueError):
            verify_draws(0, 4, 31)

    def test_rejects_missing_healthy_alarm(self):
        rows = [
            ["p", a, b, 2, [0.7, 0.5], 0.55, {"bad": [0.8, [10, 7, 9]]}]
            for a in (31, 37)
            for b in (31, 37)
        ]
        after = deepcopy(rows)
        self.assertEqual(len(list(compare(rows, after))), 4)
        after[0][5] = 0.9
        with self.assertRaises(ValueError):
            list(compare(rows, after))
