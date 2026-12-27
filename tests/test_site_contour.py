import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.site_contour import clear, features, geometry, inspect
from normal_parts.site_contour_results import apply


class ContourTest(unittest.TestCase):
    def test_one_vote_per_level(self):
        bank = [(np.array([10, 4]), np.ones(2)), (np.array([20, 4]), np.ones(2))]
        a = np.array([[10, 4, 0, 0, 0, 32], [10, 4, 1, 1, 1, 32], [10, 4, 1, 1, 1, 44]])
        np.testing.assert_array_equal(features(a, bank)[0], [2, 0, 1, 1])
        np.testing.assert_array_equal(features(a[:0], bank), np.zeros((2, 4)))
        self.assertIsNone(geometry([a], [10, 20]))

    def test_extra_preserved(self):
        self.assertTrue(clear(1, 1, -1, True, False))
        self.assertFalse(clear(1, 1, 0.1, True, True))
        self.assertFalse(clear(-1, 1, -1, True, True))
        self.assertFalse(clear(1, 1, -1, False, False))

    def test_frozen_local_support(self):
        model = Mock()
        model.measure.return_value = (1, 1)
        p = np.eye(2, dtype=bool)
        self.assertIs(inspect(model, None, p, -1, [~p], [p], p), p)
        self.assertFalse(inspect(model, None, p, -1, [], [p], p & False).any())
        self.assertTrue(p.any())

    def test_counts_only_after_decision(self):
        rows = {"a": [10, 3, 7]}
        record = ([5, 4, 1], {"a": [1, 2]})
        evidence = {"a": (-1, True, False)}
        self.assertEqual(apply(rows, record, evidence), {"a": [10, 0, 0]})
        self.assertEqual(rows["a"], [10, 3, 7])
        with self.assertRaises(ValueError):
            apply(rows, record, {})
        with self.assertRaises(ValueError):
            apply(rows, ([5, 1, 1], record[1]), evidence)
