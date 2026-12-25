import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.axis_backdrop import AxisBackdrop, curvature, trim
from normal_parts.axis_backdrop_results import audit, verify
from normal_parts.axis_completion import Atlas


class BackdropTests(unittest.TestCase):
    def test_curvature_requires_clear_trace(self):
        image = np.zeros((61, 121, 3), "uint8")
        atlas = Atlas(None, 1, 30, None, np.array([5, 12]), 20, 52)
        self.assertEqual(curvature(atlas, image), 0)
        image[30, 80:112] = 150
        self.assertLess(curvature(atlas, image), 0.01)
        image[:] = 0
        y = np.rint(30 + 3 * np.linspace(-1, 1, 32) ** 2).astype(int)
        image[y, np.arange(80, 112)] = 150
        self.assertGreater(curvature(atlas, image), 1.5)

    def test_stationary_material_must_still_be_visible(self):
        background = np.zeros((24, 24), "uint8")
        background[8:12] = 150
        image = np.zeros((24, 24, 3), "uint8")
        mask = np.ones((24, 24), bool)
        self.assertTrue(trim(mask, background, image).all())
        image[8:12] = 150
        self.assertFalse(trim(mask, background, image)[9].any())

    def test_other_routes_unchanged(self):
        prior = Mock()
        prior.predict.return_value = np.eye(2, dtype=bool)
        self.assertIs(
            AxisBackdrop(prior, None).predict(None), prior.predict.return_value
        )

    def test_reject_increasing_overlap_by_exclusion(self):
        row = {"prior": [10, 2, 8], "trim": [10, 3, 7], "bend": [10, 3, 7]}
        params = {
            "span": [10, 20],
            "calibration": [9, 40],
            "limits": [400, 320],
            "curve": 1,
        }
        with self.assertRaisesRegex(ValueError, "Invalid background"):
            audit(
                dict(params, images={"a": row}),
                dict(params, images={"a": {"ends": row["prior"]}}),
            )

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_axis_backdrop_results.json").read_text()
        )
        for pairs in verify(runs, root).values():
            for report in pairs.values():
                new, old = report["bend"], report["prior"]
                self.assertEqual(
                    new["logical_anomalies"]["mean"], old["logical_anomalies"]["mean"]
                )
                self.assertLessEqual(new["clean"], old["clean"])
                self.assertGreater(
                    new["structural_anomalies"]["dice"],
                    old["structural_anomalies"]["dice"],
                )
