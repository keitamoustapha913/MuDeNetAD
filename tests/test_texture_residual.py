import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.texture_residual import TextureResidual, hull
from normal_parts.texture_residual_results import METHODS, SOURCES, audit, verify


class TestTextureResidual(unittest.TestCase):
    def test_fill_only_inside_support(self):
        points = np.zeros((25, 32), bool)
        self.assertFalse(hull(points).any())
        points[4, 6] = points[4, 20] = points[17, 20] = True
        filled = hull(points)
        self.assertTrue(filled[points].all())
        self.assertTrue(filled[7, 17])
        self.assertFalse(filled[17, 6])
        self.assertEqual(points.sum(), 3)

    def test_missing_extent(self):
        mobile = Mock(length=None)
        self.assertIsNone(TextureResidual.learn([], [], None, mobile, 42))

    def test_threshold_is_strict(self):
        model = TextureResidual(None, None, None, {"local": 5, "neural": 4})
        mask = np.eye(9, dtype=bool)
        with patch.object(
            model, "responses", return_value={"local": (5, mask), "neural": (5, mask)}
        ):
            out = model.masks(None, None)
        self.assertFalse(out["local"].any())
        np.testing.assert_array_equal(out["neural"], mask)

    def test_fallback_cannot_expand_existing_alarm(self):
        row = {key: [8, 2, 4] for key in METHODS}
        row["neural"] = row["neural_fallback"] = [8, 3, 6]
        prior = {"images": {"a": {"guarded": row["prior"]}}}
        with self.assertRaisesRegex(ValueError, "Incorrect fallback"):
            audit({"images": {"a": row}, "limits": dict.fromkeys(SOURCES, 2)}, prior)

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]

        def load(name):
            return json.loads((root / f"normal_parts_{name}_results.json").read_text())

        runs = load("texture_residual")
        reports = verify(runs, load("scale_match"))["screw_bag"]
        self.assertEqual(reports.keys(), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs["screw_bag"][seed]["images"]), 341)
            self.assertTrue(report["neural_fallback"]["logical_anomalies"]["passed"])
            for metric in ("dice", "mean"):
                self.assertGreater(
                    report["neural_fallback"]["structural_anomalies"][metric],
                    report["prior"]["structural_anomalies"][metric],
                )
