import unittest

import numpy as np

from normal_parts.hidden_anchor import best, train_net
from normal_parts.hidden_anchor_results import compare


class TestHiddenAnchor(unittest.TestCase):
    def test_isolate_another_position(self):
        field = np.zeros((8, 13))
        field[5, 3] = 20
        field[6, 3] = 17
        field[1, 10] = 8
        value, point = best(field, [[3, 5]], 2)
        self.assertEqual(value, 8)
        np.testing.assert_array_equal(point, [10, 1])

    def test_reproducibility(self):
        x = np.random.default_rng(42).random((12, 16, 19, 2), dtype=np.float32)
        points = np.tile([[4, 4], [12, 8]], (12, 1, 1))
        a, b = [train_net(x, points, 3, 7, steps=2) for _ in range(2)]
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            np.testing.assert_array_equal(p.detach().numpy(), q.detach().numpy())

    def test_gate_and_coverage(self):
        prior = {"a": [10, 8, 90], "b": [10, 8, 9]}
        record = {
            "limits": {"intact": [0, 2], "hidden": [1, 3]},
            "minimum": 1,
            "images": {
                "a": [10, 0.2, {"intact": [0, 1, 5], "hidden": [2.5, 8, 10]}],
                "b": [10, 1, {}],
            },
        }
        result = compare(prior, record)
        self.assertEqual(result["hidden_mid"]["a"], [10, 8, 10])
        self.assertEqual(result["hidden_high"], prior)
        self.assertEqual(result["intact_low"], prior)
        record["images"]["a"][1] = 1
        with self.assertRaises(ValueError):
            compare(prior, record)
