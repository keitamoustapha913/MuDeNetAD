import unittest
from unittest.mock import Mock

import numpy as np

from partial_inventory import PartialReview
from partial_inventory_audit import combined
from role_shortage_audit import METHODS
from role_territory_audit import METHODS as ROLE_METHODS


class PartialTest(unittest.TestCase):
    def test_partial_and_complete_never_stack(self):
        image = np.zeros((3, 3, 3), "B")
        prior = np.eye(3, dtype=bool)
        model = Mock()
        reviewer = PartialReview(model, None)
        empty = np.zeros_like(prior)
        self.assertIs(reviewer.predict(image, empty), empty)
        model.options.assert_not_called()
        model.options.return_value = {"observed": prior[::-1], "trim": empty}
        self.assertIs(
            reviewer.predict(image, prior), model.options.return_value["observed"]
        )
        model.roles.predict.assert_not_called()
        model.options.return_value = {}
        self.assertIs(reviewer.predict(image, prior), model.roles.predict.return_value)
        model.roles.predict.assert_called_once_with(image, prior)
        self.assertIs(PartialReview(None, None).predict(image, prior), prior)
        travel = Mock()
        self.assertIs(
            PartialReview(None, travel).predict(image, prior),
            travel.predict.return_value,
        )

    def test_replay_disjointness_and_inventory(self):
        key = "logical_anomalies/a"
        other = "logical_anomalies/b"
        lines = ["p good/0 0 0 0 0 0", "p structural_anomalies/0 1 1 1 1 1"] + [
            f"p {k} 5 2 3 2 3" for k in (key, other)
        ]
        choices = {m: [5, 2, 3] for m in ROLE_METHODS}
        choices["network"] = [5, 4, 5]
        roles = {"p": {"42": [3, 1, [], {key: choices}]}}
        travel = {"p": {"42": None}}
        cases = {m: [5, 5, 5] for m in METHODS}
        rows = {other: cases}
        fit = [3, 0.2, rows]
        shortage = {"p": {"42": fit, "7": fit}}

        def replay():
            return combined(roles, travel, shortage, 42, lines)

        result, effects = replay()
        self.assertEqual(result["all"]["logical_anomalies"]["correct_pixels"], 9)
        self.assertEqual(effects, {"p/" + key: 1, "p/" + other: 1})
        rows[key] = cases
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            replay()
        del rows[key]
        fit[0] = 4
        with self.assertRaisesRegex(ValueError, "Different expected"):
            replay()
        shortage["p"] = {"42": None, "7": None}
        with self.assertRaisesRegex(ValueError, "qualification"):
            replay()
