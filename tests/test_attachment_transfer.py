import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.attachment_transfer import AttachmentTransfer
from normal_parts.attachment_transfer_results import audit, verify


class TransferTests(unittest.TestCase):
    def test_require_exactly_one_confident_landmark(self):
        detector = Mock()
        end = Mock()
        model = AttachmentTransfer(detector, Mock(), end, 20, 1.0)
        points = np.array([[10, 10], [20, 20], [30, 30]])
        for scores in [[2, 2, 0], [1, 0.5, 0]]:
            detector.locate.return_value = points, np.array(scores)
            self.assertIsNone(model.predict(None))
        end.predict.assert_not_called()
        detector.locate.return_value = points, np.array([2, 0.5, 0])
        self.assertIs(model.predict(None), end.predict.return_value)

    def test_abstain_without_two_landmarks(self):
        self.assertIsNone(
            AttachmentTransfer.learn(None, None, Mock(count=3), Mock(), 42)
        )

    def test_invalid_calibration(self):
        with self.assertRaisesRegex(ValueError, "Invalid landmark"):
            audit({"limit": float("nan"), "images": {"a": {}}}, {"images": {"a": {}}})

    def test_controls(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_attachment_transfer_results.json").read_text()
        )
        for pairs in verify(runs, root).values():
            for report in pairs.values():
                new, old = report["excluded"], report["prior"]
                self.assertEqual(new["logical_anomalies"], old["logical_anomalies"])
                self.assertGreater(
                    new["structural_anomalies"]["dice"],
                    old["structural_anomalies"]["dice"],
                )
