import unittest

import numpy as np

from curved_factor import fixed_edits
from curved_factor_audit import summarize


class FactorTest(unittest.TestCase):
    def test_edit_randomness_is_independent_of_training_seed(self):
        image = np.full((48, 48, 3), 120, np.uint8)
        first, second = fixed_edits(5), fixed_edits(5)
        for _ in range(5):
            for a, b in zip(
                first(image, np.random.default_rng(42)),
                second(image, np.random.default_rng(7)),
                strict=True,
            ):
                np.testing.assert_array_equal(a, b)

    def test_check_diagonal(self):
        data = {"defect": [[0.5] * 4, [[4, 0, 0]] * 5]}
        ref = ["p", [1, 2, 3], 2, [[1] * 4, [0.6] * 4, data]]
        rows = [
            ["p", i, j, 2, [1, 0.9], 0.6, {"defect": [0.5, [4, 0, 0]]}]
            for i in (1, 2)
            for j in (1, 2)
        ]
        self.assertEqual(len(list(summarize(rows, ref))), 4)
        rows[0][-1]["defect"][0] = 0.4
        with self.assertRaises(ValueError):
            list(summarize(rows, ref))
