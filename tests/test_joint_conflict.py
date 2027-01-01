import unittest
from unittest.mock import Mock, patch

import numpy as np

from joint_conflict import predict
from joint_conflict_audit import reconstruct


class JointConflictTest(unittest.TestCase):
    def test_corrected_mask_runs_through_later_stages(self):
        image = np.zeros((3, 3, 3), "B")
        prior = np.eye(3, dtype=bool)
        corrected = ~prior
        inventory = Mock()
        conflict = Mock()
        inventory.predict.side_effect = lambda _, m: m
        conflict.predict.side_effect = lambda _, m: corrected if m.sum() == 3 else m

        def trim(net, im, mask, methods):
            out = mask.copy()
            out[tuple(np.argwhere(mask)[0])] = False
            return {"trim95": out}

        with patch("joint_conflict.proposals", side_effect=trim):
            result = predict(image, prior, inventory, conflict, {42: None})
        self.assertEqual(result["first_42"].sum(), 5)
        self.assertEqual(result["last_42"].sum(), 2)
        np.testing.assert_array_equal(result["last_42"], result["joint_42"])
        self.assertEqual(inventory.predict.call_count, 2)

    def test_unchanged_input_reuses_predictions(self):
        prior = np.eye(3, dtype=bool)
        inventory, conflict = Mock(), Mock()
        inventory.predict.return_value = conflict.predict.return_value = prior
        with patch("joint_conflict.proposals", return_value={"trim95": prior}):
            result = predict(None, prior, inventory, conflict, {42: None, 7: None})
        self.assertTrue(all(v is prior for v in result.values()))
        self.assertEqual(conflict.predict.call_count, 1)
        self.assertEqual(inventory.predict.call_count, 1)

    def test_audit_guards_controls_and_coverage(self):
        prior = {"x": [5, 0, 3], "y": [0, 0, 0]}
        rows = {name: prior["x"] for name in reconstruct(prior, {}, {}, {})}
        rows["conflict"] = [5, 4, 6]
        expected = {"x": rows["conflict"]}
        result = reconstruct(prior, {"x": rows}, {}, expected)
        self.assertEqual(result["conflict"]["x"], [5, 4, 6])
        for invalid in [
            {},
            {"x": {**rows, "first_42": [5, 0, 0]}},
            {"y": rows},
            {"z": rows},
        ]:
            with self.assertRaises(ValueError):
                reconstruct(prior, invalid, {}, expected)


class EffectsTest(unittest.TestCase):
    def test_tied_and_opposing_fits_are_not_consistent_changes(self):
        from joint_conflict_effects import classify

        base = [10, 5, 10]
        for x, y, expected in [
            (5, 5, "same"),
            (4, 4, "loss"),
            (6, 7, "gain"),
            (5, 6, "mixed"),
            (4, 7, "mixed"),
        ]:
            row = {"last_42": [10, x, 10], "last_7": [10, y, 10]}
            self.assertEqual(classify(base, row, "last")[0], expected)

    def test_worst_uses_decline_repeated_in_both_runs(self):
        from joint_conflict_effects import effects

        lines = [f"p logical_anomalies/{i} 10 5 10 5 10" for i in range(3)]
        rows = [
            [
                "p",
                42,
                {
                    "logical_anomalies/0": {
                        "first_42": [10, 0, 10],
                        "first_7": [10, 4, 10],
                    },
                    "logical_anomalies/1": {
                        "first_42": [10, 2, 10],
                        "first_7": [10, 3, 10],
                    },
                },
            ]
        ]
        _, _, _, counts, worst, best = next(effects(rows, lines, "first"))
        self.assertEqual(counts["same"], 1)
        self.assertEqual(counts["loss"], 2)
        self.assertEqual(worst[0], "logical_anomalies/1")
        self.assertIsNone(best)
