import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.material_span import Span
from normal_parts.path_backdrop import PathBackdrop, describe, largest, samples
from normal_parts.path_backdrop_results import METHODS, audit, verify


class TestPathBackdrop(unittest.TestCase):
    def test_select_largest_region_and_ignore_empty_image(self):
        mask = np.zeros((12, 15), np.uint8)
        self.assertFalse(largest(mask).any())
        mask[:2, :2] = 1
        mask[6:10, 8:13] = 1
        selection = largest(mask)
        self.assertEqual(selection.sum(), 20)
        self.assertTrue(selection[9, 11])

    def test_attachment_uses_local_box_coordinates(self):
        box = np.array([[-5, -10], [5, -10], [5, 10], [-5, 10]])
        boxes = [box + [160, 10], box + [0, 15]]
        gap = Mock()
        gap.span.bounds = (10, 150)
        frame = Span(np.array([0, 10]), np.array([160, 0]), np.array([0, 1]), 50)
        desc = describe(boxes, frame, np.full(140, 52), gap)
        np.testing.assert_allclose(desc, [20, -3, 20, 2])
        np.testing.assert_allclose(
            desc, describe(boxes[::-1], frame, np.full(140, 52), gap)
        )

    def test_no_distant_background_abstains(self):
        im = np.zeros((40, 80, 3), np.uint8)
        points = np.array([[10, 10, 1], [50, 15, 1], [0, 0, -1]])
        self.assertIsNone(samples([im], np.array([points]), 50, 7, 42))

    def test_predict_returns_the_filled_mask(self):
        model = PathBackdrop(None, None)
        filled = np.ones((3, 3), bool)
        model.masks = Mock(
            return_value={"filled": filled, "retained": np.eye(3, dtype=bool)}
        )
        self.assertIs(model.predict(None), filled)

    def test_absent_model_preserves_prediction(self):
        prior = Mock()
        prior.predict.return_value = np.eye(5, dtype=bool)
        self.assertIs(
            PathBackdrop(prior, None).predict(None), prior.predict.return_value
        )

    def test_reject_increased_hit_count_after_erosion(self):
        masks = {m: [5, 1, 7] for m in METHODS}
        masks["trimmed"] = [5, 2, 4]
        with self.assertRaisesRegex(ValueError, "Invalid trimming"):
            audit(
                {"area": 3, "limits": [5, 7], "images": {"a": masks}},
                {"images": {"a": {"continuous": masks["prior"]}}},
            )

    def test_source_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_path_backdrop_results.json").read_text()
        )
        name = "splicing_connectors"
        reports = verify(runs, root)[name]
        self.assertEqual(set(reports), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs[name][seed]["images"]), 312)
            for k, masks in runs[name][seed]["images"].items():
                if k.startswith("logical_anomalies/"):
                    self.assertEqual(masks["prior"], masks["filled"])
            self.assertLessEqual(report["filled"]["clean"], report["prior"]["clean"])
            self.assertLess(
                report["filled"]["structural_anomalies"]["misses"],
                report["prior"]["structural_anomalies"]["misses"],
            )
            for group in ("combined", "logical_anomalies"):
                self.assertTrue(report["filled"][group]["passed"])
            for m in ("dice", "mean"):
                self.assertGreater(
                    report["filled"]["structural_anomalies"][m],
                    report["prior"]["structural_anomalies"][m],
                )
