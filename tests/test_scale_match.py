import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from normal_parts.scale_match import ScaleMatch, ScaleScan, match, templates
from normal_parts.scale_match_results import compare


class TestScaleMatch(unittest.TestCase):
    def test_registration_rewards_alignment(self):
        proto = np.zeros((48, 48), np.uint8)
        proto[5:25, 9:31] = 255
        tile, support = next(templates([proto]))
        image = np.zeros((260, 260), np.uint8)
        image[90:170, 90:170] = tile
        reference = image > 127
        score, out = match(image, reference, [(tile, support)])
        wrong, _ = match(image, np.roll(reference, 34, axis=1), [(tile, support)])
        self.assertGreater(score, 0.88)
        self.assertLess(wrong, 0.1)
        self.assertGreater(cv.countNonZero(np.uint8(out & reference)), 600)

    def test_nested_thresholds(self):
        im = np.zeros((3, 3, 3), np.uint8)
        model = ScaleMatch(None, [], 0.25, 0.5)
        identity = np.eye(3, dtype=bool)
        with patch.object(
            model, "proposals", return_value=[(0.5, identity, ~identity)]
        ):
            output = model.masks(im)
        self.assertTrue(output["selected"].any())
        self.assertFalse(output["extended"].any())
        with patch.object(
            model, "proposals", return_value=[(0.51, identity, ~identity)]
        ):
            output = model.masks(im)
        self.assertTrue(output["extended"].all())
        np.testing.assert_array_equal(output["guarded"], identity)

    def test_scale_scan_fallback_and_guard(self):
        prior = Mock()
        mask = np.eye(3, dtype=bool)
        prior.predict.return_value = mask
        matcher = Mock()
        matcher.masks.return_value = {"guarded": ~mask, "selected": mask}
        np.testing.assert_array_equal(ScaleScan(prior, None).predict(None), mask)
        self.assertTrue(ScaleScan(prior, matcher).predict(None).all())

    def test_complete_comparison(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads((root / "normal_parts_scale_match_results.json").read_text())
        result = compare(runs, root)["screw_bag"]
        self.assertEqual(result.keys(), {"42", "7"})
        for seed, report in result.items():
            self.assertEqual(len(runs["screw_bag"][seed]["images"]), 341)
            self.assertLess(report["guarded"]["clean"], report["union"]["clean"])
            for metric in ("dice", "mean"):
                self.assertGreater(
                    report["guarded"]["structural_anomalies"][metric],
                    report["union"]["structural_anomalies"][metric],
                )
            for variant in report.values():
                self.assertTrue(variant["logical_anomalies"]["passed"])
