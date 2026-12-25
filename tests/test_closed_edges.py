import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2 as cv
import numpy as np

from normal_parts.closed_edges import ClosedEdgeDetector, EdgeMemory, enclosing, observe
from normal_parts.closed_edges_results import replay, run


class ClosedEdgeTest(unittest.TestCase):
    def setUp(self):
        self.small = np.zeros((80, 80), bool)
        self.small[20:40, 20:40] = True
        self.large = np.zeros_like(self.small)
        self.large[15:42, 15:42] = True

    def test_outer_boundary(self):
        for best, second in [(self.small, self.large), (self.large, self.small)]:
            np.testing.assert_array_equal(enclosing(best, [second]), self.large)
        self.assertIsNone(
            enclosing(self.small, [self.small.copy(), np.roll(self.large, 30, 0)])
        )
        self.assertIsNone(enclosing(self.small, []))

    def test_requires_majority(self):
        candidate = np.zeros_like(self.small)
        candidate[10:30, 10:50] = True
        self.assertIsNone(enclosing(self.small, [candidate]))
        candidate[30, 25] = True
        self.assertIs(enclosing(self.small, [candidate]), candidate)

    def test_no_normal_evidence(self):
        image = np.zeros((100, 100, 3), np.uint8)
        self.assertIsNone(EdgeMemory.learn([image], [image]))

    def test_repeated_contours_are_normal(self):
        image = np.full((120, 120, 3), 200, np.uint8)
        cv.circle(image, (52, 60), 20, (50, 30, 10), -1)
        regions, features = observe(image)
        self.assertGreater(len(regions), 0)
        self.assertEqual(features.shape, (len(regions), 24))
        self.assertTrue(np.isfinite(features).all())
        model = EdgeMemory.learn([image], [image])
        self.assertIsNone(model.predict(image))

    def test_preserves_existing_mask(self):
        prior = Mock()
        memory = Mock()
        prior.predict.return_value = self.small
        memory.predict.return_value = self.large
        detector = ClosedEdgeDetector(prior, memory)
        self.assertIs(detector.predict(None), self.small)
        memory.predict.assert_not_called()
        prior.predict.return_value = np.zeros_like(self.small)
        self.assertIs(detector.predict(None), self.large)

    def test_rejects_inconsistent_record(self):
        rows = {"good/001": [0, 0, 0]}
        for masks in [{"enclosing": [0, 3]}, {"both": [0, 3]}, {"raw": [1, 2]}]:
            with self.assertRaises(ValueError):
                replay(rows, {"limits": [1, 1], "images": {"good/001": [0, masks]}})

    def test_archive(self):
        products = run(Path("."))
        self.assertEqual(len(products), 5)
        for name, pairs in products.items():
            for record in pairs.values():
                expected = (
                    {"structural_anomalies/019"} if name == "breakfast_box" else set()
                )
                self.assertEqual(set(record["enclosing"]["changes"]), expected)
                for group in ("logical_anomalies", "structural_anomalies", "combined"):
                    self.assertTrue(record["enclosing"]["metrics"][group]["passed"])
        for record in products["breakfast_box"].values():
            key = "structural_anomalies/019"
            t, h, p = record["enclosing"]["changes"][key]
            self.assertGreater(2 * h / (t + p), 0.95)
            self.assertGreater(h, record["both"]["changes"][key][1])
