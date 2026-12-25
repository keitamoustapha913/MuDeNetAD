import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.gap_texture import GapTexture, candidates, combine, grow
from normal_parts.gap_texture_results import METHODS, audit, verify


class TestGapTexture(unittest.TestCase):
    def test_texture_around_gap(self):
        image = np.zeros((32, 32, 3), np.uint8)
        labels = np.zeros(image.shape[:2], np.int32)
        labels[10:20, 10:20] = 1
        outline = Mock()
        outline.fields.return_value = {"learned": (labels, np.array([0, 5]))}
        self.assertEqual(next(candidates(image, outline))[0], 0.0)
        image[9, :, :] = 255
        score, mask = next(candidates(image, outline))
        self.assertGreater(score, 0.0)
        np.testing.assert_array_equal(mask, labels > 0)

    def test_replace_only_known_spare_with_correlated_gap(self):
        before = np.zeros((36, 36), bool)
        before[10:20, 10:20] = True
        extra = np.roll(before, 12, axis=1)
        empty = np.zeros_like(before)
        masks = combine(before | extra, before, before, extra)
        np.testing.assert_array_equal(masks["expanded"], before | extra)
        np.testing.assert_array_equal(masks["resolved"], grow(before))
        for old, new, spare in [
            (before, before, empty),
            (before, empty, extra),
            (empty, before, extra),
        ]:
            out = combine(before | extra, old, new, spare)
            np.testing.assert_array_equal(out["resolved"], before | extra)

    def test_inactive_route(self):
        prior = Mock()
        prior.predict.return_value = np.eye(4, dtype=bool)
        np.testing.assert_array_equal(
            GapTexture(prior).predict(None), prior.predict.return_value
        )

    def test_reject_shrinking_expansion(self):
        row = {key: [8, 2, 4] for key in METHODS}
        row["expanded"] = [8, 1, 6]
        prior = {"images": {"a": {"quartile": row["prior"]}}}
        with self.assertRaisesRegex(ValueError, "Expansion"):
            audit({"images": {"a": row}, "limits": 1.0}, prior, {"a": {}})

    def test_full_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads((root / "normal_parts_gap_texture_results.json").read_text())
        reports = verify(runs, root)["screw_bag"]
        self.assertEqual(reports.keys(), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs["screw_bag"][seed]["images"]), 341)
            self.assertEqual(report["resolved"]["clean"], report["prior"]["clean"])
            self.assertTrue(report["resolved"]["logical_anomalies"]["passed"])
            for metric in ("dice", "mean"):
                self.assertGreater(
                    report["resolved"]["structural_anomalies"][metric],
                    report["prior"]["structural_anomalies"][metric],
                )
