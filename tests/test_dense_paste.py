import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import torch

from normal_parts.dense_paste import DenseDetector, DensePaste, crops, propose, restore
from normal_parts.dense_paste_results import audit, report


class DenseTest(unittest.TestCase):
    def test_local_edit(self):
        image = np.zeros((80, 80, 3), np.uint8)
        edited = np.full_like(image, 100)
        mask = np.zeros(image.shape[:2], bool)
        mask[35:45, 35:45] = True
        local = restore(image, edited, mask)
        np.testing.assert_array_equal(local[mask], edited[mask])
        np.testing.assert_array_equal(local[:20], image[:20])
        self.assertFalse(image.any())

    def test_shape_and_reproducibility(self):
        image = np.zeros((176, 210, 3), np.uint8)
        cv.circle(image, (52, 60), 20, (50, 30, 200), -1)
        x, y = crops([image, image])
        self.assertEqual(x.shape, (4, 6, 64, 64))
        self.assertTrue(y[0].any())
        self.assertFalse(y[1].any())
        state = torch.random.get_rng_state()
        a = DensePaste.fit([(x, y)], 7, steps=2)
        b = DensePaste.fit([(x, y)], 7, steps=2)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        field = a.field(image)
        np.testing.assert_array_equal(field, b.field(image))
        self.assertEqual(field.shape, (88, 105))

    def test_maximum_is_strict(self):
        model = Mock()
        model.field.side_effect = [np.full((16, 16), z, "f") for z in [1, 3, 3, 4]]
        im = np.zeros((32, 32, 3), np.uint8)
        detector = DenseDetector.calibrate(model, [im, im])
        self.assertFalse(detector.predict(im).any())
        self.assertTrue(detector.predict(im).all())

    def test_selects_peak_component(self):
        field = np.full((30, 40), -10, "f")
        field[5:15, 5:14] = 3
        field[20:27, 24:34] = 5
        peak, mask = propose(field, (60, 80))
        self.assertAlmostEqual(peak, 5, places=5)
        self.assertTrue(mask[46, 58])
        self.assertFalse(mask[20, 20])

    def test_rejections_count_as_misses(self):
        result = report([[10, 10, 10, 2], [5, 5, 5, 1]], 1)
        self.assertEqual(result, {"images": 2, "alarms": 1, "hits": 1, "mean": 50})

    def test_rejects_bad_counts_and_missing_edits(self):
        old = {"stress": {"a": [10]}, "images": {"good/a": [0]}}
        row = {
            "limit": 1,
            "stress": {"a": [10, 2, 2, 0.1]},
            "local": {"a": [10, 2, 2, 0.1]},
            "images": {"good/a": [0, 0, 2, 0.1]},
        }
        audit(row, old)
        row["local"]["a"][1] = 3
        with self.assertRaises(ValueError):
            audit(row, old)
        row["local"].clear()
        with self.assertRaises(ValueError):
            audit(row, old)

    def test_positive_floor(self):
        model = Mock()
        model.field.return_value = np.full((16, 16), -0.25, "f")
        im = np.zeros((32, 32, 3), np.uint8)
        detector = DenseDetector(model, -1)
        self.assertTrue(detector.predict(im).all())
        self.assertFalse(detector.predict(im, positive=True).any())

    def test_archived_study(self):
        from pathlib import Path

        from normal_parts.dense_paste_results import run

        results = run(Path("."))
        for seed, study in results["shared"].items():
            methods = study["summary"]
            self.assertEqual(methods["proposals"]["stress"]["images"], 575)
            self.assertGreater(methods["calibrated"]["stress"]["hits"], 250)
            self.assertLess(
                methods["positive"]["good"]["alarms"],
                methods["calibrated"]["good"]["alarms"],
            )
            for p in study["products"].values():
                self.assertFalse(any(h for t, h, area in p["changes"].values()))
            self.assertEqual(set(results["held"][seed]["products"]), {"breakfast_box"})
