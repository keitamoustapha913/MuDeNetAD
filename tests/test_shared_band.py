import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.landmark_band import BandDetector
from normal_parts.shared_band_results import audit
from normal_parts.shared_offset import SharedOffset, ShiftNet


class SharedBandTests(unittest.TestCase):
    def test_injected_network_only_builds_a_new_reference(self):
        from normal_parts.spot_context import SpotDetector

        prior = SpotDetector(Mock(), Mock(), Mock(radius=8))
        prior.detector.locate.return_value = (
            np.array([[12, 12], [12, 12], [0, 0]]),
            np.array([3, 3, -2]),
        )
        im = np.ones((25, 25, 3), np.uint8)
        net = ShiftNet()
        with (
            patch(
                "normal_parts.inner_contact.ContactDetector.learn", return_value=prior
            ),
            patch("normal_parts.landmark_band.LandmarkBand.learn"),
            patch.object(ShiftNet, "fit") as fit,
        ):
            detector = BandDetector.learn([im] * 12, [im], shift_net=net)
        fit.assert_not_called()
        self.assertIsInstance(detector.offset, SharedOffset)
        self.assertIs(detector.offset.net, net)
        self.assertEqual(len(detector.offset.ref.templates), 8)

    def test_retry_only_and_preserve_larger_prior(self):
        keys = [
            "logical_anomalies/001",
            "structural_anomalies/001",
            "structural_anomalies/002",
        ]
        rows = {keys[0]: [10, 9, 10], keys[1]: [10, 0, 0], keys[2]: [10, 0, 0]}
        original = {k: [10, [], {}] for k in keys}
        original[keys[1]][2] = {"42": {"original": [3, 4]}}
        study = {"images": {k: [10, {"held": [7, 8]}] for k in keys}}
        with self.assertRaises(ValueError):
            audit(rows, study, original, "42")
        study["images"][keys[1]][1]["original"] = [3, 4]
        report = audit(rows, study, original, "42")
        self.assertEqual(
            report["held"]["changes"], {keys[1]: [10, 3, 4], keys[2]: [10, 7, 8]}
        )
        self.assertEqual(report["original"], report["ridge"])

    def test_real_transfer_replay(self):
        from pathlib import Path

        from normal_parts.shared_band_results import run

        data = run(Path(__file__).resolve().parents[1])
        for method in ("held", "shared"):
            self.assertEqual(data["7"][method], data["7"]["original"])
            result = data["42"][method]["metrics"]
            before = data["42"]["original"]["metrics"]
            self.assertEqual(result["clean"], before["clean"])
            self.assertEqual(result["logical_anomalies"], before["logical_anomalies"])
            self.assertGreater(
                result["structural_anomalies"]["mean"],
                before["structural_anomalies"]["mean"],
            )
