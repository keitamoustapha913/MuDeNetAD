import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.shared_live import Inspector
from normal_parts.shared_live_report import audit, load, report


class TestInspector(unittest.TestCase):
    def test_select_from_pixels(self):
        images = np.zeros((12, 8, 9, 3), np.uint8)
        mask = np.eye(8, 9, dtype=bool)
        with (
            patch("normal_parts.shared_live.ArrayInspector.learn", return_value=None),
            patch("normal_parts.shared_live.ReviewedBlend.learn", return_value=None),
            patch("normal_parts.shared_live.Span.learn") as fit,
        ):
            fit.return_value.predict.return_value = (mask, "conflict")
            inspector = Inspector.learn(images, images, 7)
            fit.assert_called_once_with(images, images, 7)
            self.assertIs(inspector.predict(images[0]), mask)

    def test_validate_shape(self):
        model = Inspector("motion", Mock(), (8, 9, 3))
        with self.assertRaises(ValueError):
            model.predict(np.zeros((9, 8, 3), np.uint8))
        model.model.predict.return_value = np.zeros((8, 9), np.float32)
        with self.assertRaises(ValueError):
            model.predict(np.zeros(model.shape, np.uint8))

    def test_pixel_totals(self):
        for seed in (42, 7):
            selected, routes = load(seed)
            audit(seed, selected, routes)
            metrics = report(selected)
            self.assertEqual(metrics["targets"], 15)
            self.assertEqual(len(set(routes.values())), 5)
            for group in ("logical_anomalies", "structural_anomalies", "combined"):
                rows = [
                    row
                    for photos in selected.values()
                    for key, row in photos.items()
                    if group == "combined" or key.split("/")[0] in ("good", group)
                ]
                n, h, a = np.sum(rows, axis=0)
                self.assertAlmostEqual(
                    metrics["all"][group]["pooled"], 200 * h / (n + a)
                )
