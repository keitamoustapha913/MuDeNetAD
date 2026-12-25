import unittest

import numpy as np

from normal_parts.adaptive_origin import agreement, choose
from normal_parts.adaptive_origin_results import compare


class AdaptiveOriginTests(unittest.TestCase):
    def setUp(self):
        self.candidates = {
            k: {
                "agreement": 0.95 if k <= 4 else 0.90,
                "sizes": [2] * k,
                "variable": [True] * k,
            }
            for k in range(2, 9)
        }
        self.prior = {"image": [10, 2, 5]}
        self.record = {
            "candidates": self.candidates,
            "selected": 4,
            "images": {
                "image": [
                    10,
                    {
                        "local": [3, 4],
                        "missing": [4, 6],
                        "both": [7, 10],
                        "whole": [8, 12],
                    },
                ]
            },
        }

    def test_select_finest_reliable(self):
        self.assertEqual(choose(self.candidates), 4)
        self.candidates[4]["variable"] = [False] * 3 + [True]
        self.assertEqual(choose(self.candidates), 3)
        for v in self.candidates.values():
            v["agreement"] = 0.90
        self.assertIsNone(choose(self.candidates))

    def test_equal_region_weight(self):
        labels = np.array([[0, 0], [0, 1]])
        pred = np.stack([labels, labels * 0])
        np.testing.assert_array_equal(agreement(labels, pred, 2), [[1, 1], [1, 0]])

    def test_replay_preserves_prior_in_fill_control(self):
        rows = compare(self.prior, self.record)
        self.assertEqual(rows["fill"], self.prior)
        self.assertEqual(rows["both"]["image"], [10, 7, 10])

    def test_reject_bad_evidence(self):
        for data in (
            {"selected": 5},
            {"images": {}},
            {"images": {"image": [10, {"both": [1, 2]}]}},
        ):
            with self.assertRaises(ValueError):
                compare(self.prior, self.record | data)
