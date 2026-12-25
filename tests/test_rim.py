import unittest
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from normal_parts.rim import RimSurface, evidence, profiles, segment
from normal_parts.rim_check import compare


class TestRim(unittest.TestCase):
    def test_constant_and_neutral(self):
        image = np.full((140, 140, 3), 120, np.uint8)
        row = (70, 70, 64)
        self.assertEqual(evidence(profiles(image, row)).max(), 0)
        cv.circle(image, (70, 70), 12, (210, 210, 210), -1)
        self.assertLess(evidence(profiles(image, row)).max(), 1e-4)

    def test_relative_contrast(self):
        a = np.zeros((1, 12, 6), "f")
        a[:, 5:, 0] = 50
        b = a.copy()
        b[:, :, 3:] = 30
        first, second = evidence(a), evidence(b)
        np.testing.assert_array_equal(first[0], second[0])
        self.assertGreater(first[1].max(), second[1].max())

    def test_center_connected(self):
        im = np.full((64, 64, 3), 180, np.uint8)
        cv.circle(im, (30, 30), 7, (20, 40, 60), -1)
        expected = im[:, :, 0] == 20
        im[41:43, 30:32] = [20, 40, 60]
        area, refined = segment(im, (30, 30), 15)
        self.assertGreater(area.sum(), expected.sum())
        np.testing.assert_array_equal(expected, refined)

    def test_calibration(self):
        def components(im):
            return np.array([[70, 70, 64]]), [int(im[0, 0, 0])]

        normal = np.full((140, 140, 3), 100, np.uint8)
        validation = normal.copy()
        cv.circle(validation, (70, 70), 12, (60, 100, 100), -1)
        other = normal.copy()
        other[0, 0] = 0
        model = RimSurface.learn(
            SimpleNamespace(components=components), [normal, other], [validation], 42
        )
        self.assertEqual(set(model.limits), {100})
        self.assertEqual(list(model.proposals(validation)), [])
        damaged = normal.copy()
        cv.circle(damaged, (70, 70), 12, (0, 100, 100), -1)
        self.assertTrue(compare([model], damaged)["refined"][70, 70])

    def test_require_coincident_responses(self):
        from unittest.mock import patch

        row = np.array([70, 70, 64])
        inventory = SimpleNamespace(components=lambda im: ([row], [0]))
        model = RimSurface(inventory, {0: np.ones((2, 6))})
        image = np.zeros((140, 140, 3), np.uint8)
        fields = np.zeros((2, 729, 6))
        fields[0, 0, 1] = fields[1, 0, 2] = fields[1, 1, 1] = 2
        with patch("normal_parts.rim.evidence", return_value=fields):
            self.assertIsNone(model.predict(image))
            fields[1, 0, 1] = 2
            self.assertTrue(model.predict(image).any())

    def test_existing_decisions_preserved(self):
        from unittest.mock import Mock

        from normal_parts.shared_inventory import SharedInventory

        detector = SharedInventory.__new__(SharedInventory)
        model = Mock()
        detector.rims = [model]
        area = np.eye(10, dtype=bool)
        model.predict.return_value = area
        for strength, events in [(0, ["existing"]), (1, []), (0, [])]:
            detector.primary = Mock(return_value=(area.astype("f") * strength, events))
            _, result = detector.predict(np.zeros((10, 10, 3), np.uint8))
            self.assertEqual(result, events if events or strength else ["rim_color"])
        model.predict.assert_called_once()


class RimArchive(unittest.TestCase):
    def test_isolated_and_integrated_counts(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        baseline = json.loads(
            (root / "normal_parts_integrated_benchmark_results.json").read_text()
        )
        archive = json.loads((root / "normal_parts_rim_results.json").read_text())
        self.assertEqual(
            archive["options"], {**baseline["options"], "learn_rims": True}
        )
        self.assertEqual(archive["summary"], summarize(archive["runs"]))
        key = "structural_anomalies/061"
        for seed in ("42", "7"):
            original = baseline["runs"]["breakfast_box"][seed]
            updated = archive["runs"]["breakfast_box"][seed]
            controls = archive["controls"][seed]
            self.assertEqual(updated["rims"], controls["limits"])
            methods = controls["counts"]
            self.assertIn("good/064", methods["raw"])
            self.assertEqual(set(methods["joint"]), {key})
            self.assertEqual(set(methods["final"]), {key})
            self.assertEqual(original["counts"][key][1], 0)
            self.assertEqual(
                updated["counts"], {**original["counts"], **methods["final"]}
            )
            h, p, t = methods["final"][key]
            a, b, c = methods["joint"][key]
            self.assertGreater(h / (p + t), a / (b + c))
            self.assertGreater(2 * h / (p + t), 0.5)
