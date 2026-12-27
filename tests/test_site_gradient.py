import unittest

import numpy as np

from normal_parts.site_gradient import bands, select, stable
from normal_parts.site_gradient_results import apply


class ProfileTest(unittest.TestCase):
    def test_require_all_bands(self):
        self.assertEqual(select([3, 3, 3], True), 0)
        self.assertIsNone(select([3, 2, 3], True))
        self.assertIsNone(select([3, 3, 3], False))
        x = np.ones((2, 19))
        x[0, 8] = 30
        x[1] = 5
        np.testing.assert_array_equal(bands(x), [[1, 1, 1], [5, 5, 5]])

    def test_both_level_checks(self):
        a = [[0, 0, -1, 2], [False, False, False, False], [1, 0]]
        b = [[1, 0, -2, 0], [False, True, False, False], [1, 0]]
        np.testing.assert_array_equal(
            stable({"42": a, "7": b}), [True, False, False, False]
        )
        b[2][1] = 1
        self.assertFalse(stable({"42": a, "7": b}).any())

    def test_replay(self):
        a = [[0], [False], [1, 0]]
        rows = {"n": {"k": [20, 0, 10]}}
        data = {"n": {"scores": [[3, 3, 3]], "rows": {"k": {"0": [10, 20]}}}}
        fill = {"n": {"scores": {"42": a, "7": a}, "keys": ["k"]}}
        self.assertEqual(apply(rows, data, fill)["n"]["k"], [20, 10, 20])
        self.assertEqual(rows["n"]["k"], [20, 0, 10])
        fill["n"]["keys"] = ["other"]
        with self.assertRaises(ValueError):
            apply(rows, data, fill)
