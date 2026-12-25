import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2 as cv
import numpy as np

from normal_parts.landmark_band import BandDetector
from normal_parts.landmark_offset import LandmarkOffset
from normal_parts.landmark_offset_results import audit, run


class OffsetTests(unittest.TestCase):
    def test_correct_hidden_shifts(self):
        image = np.zeros((100, 100, 3), np.uint8)
        cv.circle(image, (50, 50), 15, (220, 135, 90), -1)
        components = Mock()
        components.locate.return_value = np.array([[50.0, 50.0, 20.0]])
        offset = LandmarkOffset.learn(components, [image] * 24, 42)
        points = np.array([[55.0, 51.0, 20.0], [47.0, 45.0, 20.0]])
        corrected = offset.refine(image, points)
        self.assertLess(
            np.linalg.norm(corrected[:, :2] - 50),
            np.linalg.norm(points[:, :2] - 50) / 2,
        )
        np.testing.assert_array_equal(corrected[:, 2], points[:, 2])
        self.assertEqual(points[0, 0], 55)
        self.assertIsNone(offset.refine(image, None))

    def test_absent_components(self):
        components = Mock()
        components.locate.return_value = None
        self.assertIsNone(LandmarkOffset.learn(components, [None], 42))

    def test_offset_only_after_missing_layer(self):
        prior, model, offset = Mock(), Mock(), Mock()
        before = np.eye(3, dtype=bool)
        layer = np.ones_like(before)
        prior.predict.return_value = before
        match = ({"all": layer, "wide": layer}, {"all": 5, "wide": 6})
        model.at_positions.side_effect = [match, ({}, {}), match]
        detector = BandDetector(prior, model, offset)
        self.assertIs(detector.predict(None), layer)
        offset.refine.assert_not_called()
        self.assertIs(detector.predict(None), layer)
        offset.refine.assert_called_once()

    def test_invalid_candidate_coverage(self):
        key = "structural_anomalies/001"
        study = {
            "errors": [2, 1],
            "images": {key: [10, [0, 0, 0], {"7": {"refined": [1, 1]}}]},
        }
        ref = {"fits": {"7": {}}, "images": {key: [10, {}]}}
        with self.assertRaisesRegex(ValueError, "exceeds"):
            audit({key: [10, 0, 0]}, study, ref)

    def test_refits(self):
        report = run(Path(__file__).resolve().parents[1])
        trials = report["trials"]["breakfast_box"]
        for trial in trials["42"].values():
            before, after = (trial[k]["metrics"] for k in ("original", "fallback"))
            self.assertGreater(
                after["structural_anomalies"]["mean"],
                before["structural_anomalies"]["mean"],
            )
            self.assertEqual(after["clean"], before["clean"])
            self.assertEqual(after["logical_anomalies"], before["logical_anomalies"])
        for trial in trials["7"].values():
            self.assertEqual(trial["original"], trial["fallback"])
