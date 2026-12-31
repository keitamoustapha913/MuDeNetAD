import unittest
from unittest.mock import Mock

import numpy as np

from inventory_review import InventoryReview
from inventory_review_audit import compare
from role_territory_audit import METHODS


class InventoryReviewTest(unittest.TestCase):
    def test_exact_match_wins_and_empty_masks_stay_empty(self):
        image = np.zeros((20, 20, 3), "B")
        prior = np.eye(20, dtype=bool)
        roles, travel = Mock(), Mock()
        review = InventoryReview(roles, travel)
        expanded = prior | prior[::-1]
        roles.candidates.return_value = {"original": prior, "network": expanded}
        self.assertIs(review.predict(image, prior), expanded)
        empty = np.zeros_like(prior)
        self.assertIs(review.predict(image, empty), empty)
        travel.predict.assert_not_called()
        self.assertIs(review.predict(image, prior[::-1]), travel.predict.return_value)

    def test_disjoint_replay(self):
        lines = [
            f"{p} {s}"
            for p in ["a", "b"]
            for s in [
                "good/1 0 0 0 0 0",
                "logical_anomalies/2 4 2 3 2 3",
                "structural_anomalies/3 5 4 4 4 4",
            ]
        ]
        key = "logical_anomalies/2"
        cases = {k: [4, 2, 3] for k in METHODS}
        cases["network"] = [4, 4, 5]
        roles = {"a": {"42": [2, 1, [], {key: cases}]}, "b": {"42": None}}
        travel = {
            "b": {
                "42": [
                    0.1,
                    [],
                    {
                        key: {
                            m: [4, 4, 4]
                            for m in ["observed", "median", "upper", "reachable"]
                        }
                    },
                ]
            },
            "a": {"42": None},
        }
        result, changes = compare(roles, travel, 42, lines)
        self.assertEqual(len(changes), 2)
        self.assertEqual(result["all"]["logical_anomalies"]["correct_pixels"], 8)
        travel["a"] = travel["b"]
        with self.assertRaisesRegex(ValueError, "Both models active"):
            compare(roles, travel, 42, lines)
