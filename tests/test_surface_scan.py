import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.landmark_surface import LandmarkSurface, paint, profile
from normal_parts.surface_scan import SurfaceScan
from normal_parts.surface_scan_results import METHODS, audit, verify


class TestSurfaceScan(unittest.TestCase):
    def test_strip_projection_in_both_directions(self):
        box = np.array([[5, 5], [25, 5], [25, 45], [5, 45]])
        for direction in (1, -1):
            m = np.zeros((50, 30), np.uint8)
            paint(
                m,
                box,
                np.array([0, 40 * direction]),
                np.array([True, False, False, True]),
            )
            self.assertTrue(m[8, 14] and m[40, 14])
            self.assertFalse(m[25].any())
            self.assertFalse(m[:, 3].any())

    def test_profile_faces_other_landmark(self):
        box = np.array([[5, 5], [25, 5], [25, 45], [5, 45]])
        im = np.zeros((50, 30, 3), np.uint8)
        im[:, 15:] = 255
        first, _ = profile(im, box, np.array([1, 0]))
        flipped, _ = profile(im, box, np.array([-1, 0]))
        np.testing.assert_array_equal(first, flipped[:, ::-1])
        self.assertGreater(first[0, -1], first[0, 0])

    def test_surplus_uses_normal_locations(self):
        model = LandmarkSurface(None, 5, None, 1, np.array([[10, 10], [90, 10]]), 0)
        boxes = [
            np.array([[0, 0], [6, 0], [6, 6], [0, 6]]) + [x, 7] for x in (47, 87, 7)
        ]
        im = np.zeros((20, 100, 3), np.uint8)
        with patch("normal_parts.landmark_surface.parts", return_value=boxes):
            masks = model.masks(im, np.ones(im.shape[:2], bool))
        for name in set(METHODS) - {"prior"}:
            self.assertTrue(masks[name][10, 50])
            self.assertFalse(masks[name][10, 10] or masks[name][10, 90])

    def test_other_routes_unchanged(self):
        prior = Mock()
        prior.predict.return_value = np.eye(5, dtype=bool)
        self.assertIs(
            SurfaceScan(prior, None).predict(None), prior.predict.return_value
        )

    def test_reject_inconsistent_surplus(self):
        masks = {m: [2, 1, 1] for m in METHODS}
        masks["extra"] = [2, 2, 2]
        with self.assertRaisesRegex(ValueError, "Inconsistent extra"):
            audit(
                {"centers": [[0, 0], [1, 1]], "limits": [2, 1], "images": {"a": masks}},
                {"images": {"a": masks["prior"]}},
            )

    def test_source_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads((root / "normal_parts_surface_scan_results.json").read_text())
        name = "splicing_connectors"
        reports = verify(runs, root)[name]
        self.assertEqual(set(reports), {"42", "7"})
        for seed, report in reports.items():
            rows = runs[name][seed]["images"]
            self.assertEqual(len(rows), 312)
            for k, v in rows.items():
                if not k.startswith("structural_anomalies/"):
                    self.assertEqual(v["prior"], v["local"])
            for group in ("combined", "logical_anomalies"):
                self.assertTrue(report["local"][group]["passed"])
            for method in ("prior", "extra", "entire", "mixed"):
                for m in ("dice", "mean"):
                    self.assertGreater(
                        report["local"]["structural_anomalies"][m],
                        report[method]["structural_anomalies"][m],
                    )
