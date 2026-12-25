import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.stroke_surface import StrokeContext, choose, stroke
from normal_parts.stroke_surface_results import baseline, combine, compact, replay


class StrokeSurfaceTests(unittest.TestCase):
    def test_artificial_mark(self):
        image = np.full((64, 64, 3), 170, np.uint8)
        altered, label = stroke(image, np.random.default_rng(42))
        self.assertEqual(altered.shape, image.shape)
        self.assertGreater(label.max(), 0)
        self.assertLessEqual(label.max(), 1)
        self.assertFalse(np.array_equal(altered, image))
        np.testing.assert_array_equal(altered[label == 0], image[label == 0])
        repeat, mask = stroke(image, np.random.default_rng(42))
        np.testing.assert_array_equal(altered, repeat)
        np.testing.assert_array_equal(mask, label)

    def test_multiscale_confirmation(self):
        self.assertIsNone(choose({"all_7": 1, "held_3": 2}))
        self.assertIsNone(choose({"all_13": 2, "held_1": 3}))
        self.assertEqual(choose({"all_7": 1, "held_1": 3, "trim1_7": 4}), 1)
        self.assertEqual(choose({"all_7": 1, "all_13": 3, "trim1_7": 4}), 4)
        self.assertIsNone(choose({"all_7": 1, "all_13": 3}))

    def test_preserve_old_prediction_and_skip_empty_trim(self):
        a, b, c = Mock(), Mock(), Mock()
        model = StrokeContext(a, b, c)
        image = np.zeros((4, 4, 3))
        mask = np.eye(4, dtype=bool)
        a.predict.return_value = mask
        self.assertIs(model.predict(image), mask)
        b.masks.assert_not_called()
        a.predict.return_value = np.zeros_like(mask)
        b.masks.return_value = {
            "all_7": mask,
            "all_13": mask,
            "trim1_7": np.zeros_like(mask),
        }
        c.masks.return_value = {"all_7": mask, "held_1": mask, "trim1_7": mask}
        self.assertIs(model.predict(image), mask)

    def test_incomplete_or_impossible_counts(self):
        for images in ({}, {"a": [2, {}]}, {"a": [1, {"all_7": [1, 2, 2]}]}):
            with self.assertRaises(ValueError):
                compact({"a": [1, 0, 0]}, {"images": images, "limits": {}})

    def test_replay(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads(
            (root / "normal_parts_stroke_surface_results.json").read_text()
        )
        reports = replay(root)
        before = baseline(root)
        for seed, expected in (("42", 46), ("7", 54)):
            misses = 0
            for name, pairs in reports.items():
                record = data[name][seed]
                rows = before[name][seed]
                metrics = pairs[seed]["metrics"]
                self.assertEqual(
                    set(record["selected"]["changes"]), set(combine(rows, record))
                )
                for k, (_, hits, _) in record["selected"]["changes"].items():
                    self.assertTrue(k.startswith("structural_anomalies/"))
                    self.assertEqual(rows[k][2], 0)
                    self.assertGreater(hits, 0)
                for key in ("combined", "logical_anomalies", "structural_anomalies"):
                    self.assertTrue(metrics[key]["passed"])
                self.assertEqual(metrics["logical_anomalies"]["misses"], 0)
                misses += metrics["structural_anomalies"]["misses"]
            self.assertEqual(misses, expected)
