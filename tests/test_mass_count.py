import unittest

import numpy as np

from normal_parts.mass_count import classify, fit_counts
from normal_parts.mass_count_results import compare


class TestMassCount(unittest.TestCase):
    def test_synthetic_counts(self):
        for seed in (42, 7):
            net = fit_counts(np.linspace(0.8, 1.2, 100), seed)
            np.testing.assert_array_equal(
                classify(net, [0.0, 0.9, 1.1, 1.9]), [0, 1, 1, 2]
            )

    def test_priority_and_empty(self):
        prior = {"a": [10, 1, 2], "b": [4, 1, 2], "c": [0, 0, 9]}
        record = {
            "images": {
                "a": [10, {"divider": [2, 4], "neural_repeat": [9, 10]}],
                "b": [4, {"divider": [3, 3]}],
                "c": [0, {}],
            }
        }
        rows = compare(prior, record, True)
        self.assertEqual(
            rows["neural_repeat"], {"a": [10, 9, 10], "b": [4, 3, 3], "c": [0, 0, 0]}
        )
        self.assertEqual(rows["before"], prior)
        with self.assertRaises(ValueError):
            compare(prior, record, False)
        with self.assertRaises(ValueError):
            compare(prior, {"images": {}}, True)
        record["images"]["a"][1]["neural_repeat"] = [11, 11]
        with self.assertRaises(ValueError):
            compare(prior, record, True)
