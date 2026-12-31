import unittest
from unittest.mock import patch

import numpy as np

from role_territory import Territory, labels, ordered, territory
from role_territory_audit import METHODS, replay


class TerritoryTest(unittest.TestCase):
    def test_alignment_independent_of_detection_order(self):
        points = np.array([[[1, 4], [2, 1], [1, 8]], [[2, 1], [1, 8], [1, 4]]])
        a, b = ordered(points, np.array([0, 1]))
        np.testing.assert_array_equal(a, b)

    def test_nearest_role_and_background(self):
        points = np.array([[[1, 1], [6, 1]]])
        _, owner, valid = labels(points, 2, (8, 8))
        self.assertEqual(owner[0, 1, 6], 1)
        self.assertTrue(valid[0, 1, 1])
        self.assertFalse(valid[0, 7, 7])

    def test_training_repeatable(self):
        points = np.array([[[4, 4], [12, 4]], [[12, 5], [4, 5]]])
        a = territory(points, 3, (16, 16), 42, steps=4)
        b = territory(points, 3, (16, 16), 42, steps=4)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_same_size_wrong_location_keeps_prior(self):
        model = Territory(*([None] * 9))
        prior = np.eye(10, dtype=bool)
        with patch.object(
            model,
            "candidates",
            return_value={"original": prior[::-1], "network": np.ones_like(prior)},
        ):
            self.assertIs(model.predict(None, prior), prior)

    def test_impossible_expansion_rejected(self):
        lines = [
            "a good/1 0 0 0 0 0",
            "a logical_anomalies/2 4 2 3 2 3",
            "a structural_anomalies/3 5 4 4 4 4",
        ]
        row = {k: [4, 2, 3] for k in METHODS}
        row["network"] = [4, 3, 4]
        data = {"a": {"42": [2, 1, [], {"logical_anomalies/2": row}]}}
        self.assertEqual(
            replay(data, 42, lines)["network"][0], {"a/logical_anomalies/2": 1}
        )
        row["network"] = [4, 4, 4]
        with self.assertRaisesRegex(ValueError, "expansion"):
            replay(data, 42, lines)
