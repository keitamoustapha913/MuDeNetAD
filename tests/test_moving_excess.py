import unittest

import numpy as np

from moving_excess import selected, surplus
from moving_excess_audit import replay


class ExcessTests(unittest.TestCase):
    def test_blame_each_indistinguishable_copy(self):
        labels = np.array([2, 0, 1, 1, 1, 2])
        np.testing.assert_array_equal(surplus(labels, [1, 2, 2]), labels == 1)
        np.testing.assert_array_equal(
            surplus(labels[::-1], [1, 2, 2]), (labels == 1)[::-1]
        )

    def test_strict_limit_and_rank(self):
        scores = np.array([0.8, 0.5, 0.9, 0.8])
        self.assertIsNone(selected(scores, 3, 0.5))
        np.testing.assert_array_equal(selected(scores, 2, 0.5), [2, 0, 3])

    def test_replace_without_mutating_previous(self):
        source = {"photo": [10, 7, 90]}
        options = {
            "photo": {key: [10, 8, 9] for key in ["all", "last", "type", "specific"]}
        }
        self.assertEqual(replay(source, options, "type", True)["photo"], [10, 8, 9])
        self.assertEqual(replay(source, options, "type", False)["photo"], [10, 7, 90])
        with self.assertRaises(ValueError):
            replay({"photo": [9, 7, 90]}, options, "all", True)
