import unittest
from unittest.mock import Mock, patch

import numpy as np

from joint_inspector import JointInspector, JointReview
from joint_inspector_audit import audit


class JointInspectorTest(unittest.TestCase):
    def test_inventory_runs_before_boundary_and_empty_stays_empty(self):
        image = np.zeros((24, 24, 3), "B")
        empty = np.zeros(image.shape[:2], bool)
        original = np.eye(24, dtype=bool)
        expanded = original | original[::-1]
        source, inventory = Mock(), Mock()
        source.predict.side_effect = [empty, original]
        inventory.predict.return_value = expanded
        review = JointReview(inventory, None)
        inspector = JointInspector(source, review)
        with patch(
            "joint_inspector.proposals", return_value={"trim95": original}
        ) as propose:
            self.assertIs(inspector.predict(image), empty)
            inventory.predict.assert_not_called()
            self.assertIs(inspector.predict(image), original)
            inventory.predict.assert_called_once_with(image, original)
            propose.assert_called_once_with(None, image, expanded, methods=("trim95",))

    def test_audit_counts_wins_and_rejects_changed_alarms(self):
        lines = [
            "p good/0 0 0 0 0 0",
            "p logical_anomalies/0 4 2 3 2 3",
            "p structural_anomalies/0 4 3 4 3 4",
        ]
        row = ["p", 7, 3, {"logical_anomalies/0": [4, 4, 4]}]
        before, after, effects = audit([row], lines, 7)
        self.assertEqual(effects, {"logical_anomalies": [0, 0, 1]})
        self.assertGreater(after["passed"], before["passed"])
        for bad in [
            [],
            [row, row],
            [["p", 7, 3, {"good/0": [0, 0, 1]}]],
            [["p", 7, 3, {"logical_anomalies/0": [4, 0, 0]}]],
        ]:
            with self.assertRaises(ValueError):
                audit(bad, lines, 7)
