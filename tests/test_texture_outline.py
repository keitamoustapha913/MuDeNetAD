import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.texture_outline import TextureScan, refine
from normal_parts.texture_outline_results import METHODS, audit, verify


class TestTextureOutline(unittest.TestCase):
    def test_strict_detection_then_independent_localization(self):
        image = np.zeros((35, 35, 3), np.uint8)
        mask = np.zeros(image.shape[:2], bool)
        mask[6:10, 6:10] = True
        extra = np.zeros_like(mask)
        extra[8:24, 8:24] = True
        responses = {"neural": (16, mask), "local": (256, extra)}
        self.assertFalse(any(m.any() for m in refine(image, responses, 16, 5).values()))
        outputs = refine(image, responses, 15, 5)
        np.testing.assert_array_equal(outputs["registered"], extra)
        np.testing.assert_array_equal(outputs["core"], mask)
        responses["local"] = (256, np.roll(extra, 6, axis=0))
        for m in refine(image, responses, 15, 5).values():
            np.testing.assert_array_equal(m, mask)

    def test_preserve_prior(self):
        prior = Mock()
        mask = np.eye(9, dtype=bool)
        prior.predict.return_value = mask
        texture = Mock()
        np.testing.assert_array_equal(TextureScan(prior, texture).predict(None), mask)
        texture.responses.assert_not_called()

    def test_invalid_prior_change(self):
        row = {key: [8, 2, 4] for key in METHODS}
        row["closed"] = [8, 3, 6]
        prior = {
            "images": {"a": {"neural_fallback": row["neural"], "prior": row["neural"]}},
            "limits": {},
        }
        with self.assertRaisesRegex(ValueError, "Overwrote"):
            audit({"images": {"a": row}, "limits": {}}, prior)

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_texture_outline_results.json").read_text()
        )
        reports = verify(runs, root)["screw_bag"]
        self.assertEqual(reports.keys(), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs["screw_bag"][seed]["images"]), 341)
            for metric in ("dice", "mean"):
                self.assertGreater(
                    report["registered"]["structural_anomalies"][metric],
                    report["neural"]["structural_anomalies"][metric],
                )
