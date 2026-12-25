import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.region_lines import (
    RegionLines,
    bundles,
    color_model,
    color_score,
    segments,
)


class RegionLineTests(unittest.TestCase):
    def test_fragment_alignment(self):
        lines = np.float32(
            [
                [[0, 0], [30, 0]],
                [[44, 4], [20, 4]],
                [[0, 10], [30, 10]],
                [[12, 0], [12, 25]],
                [[50, 0], [80, 0]],
            ]
        )
        scores, near = bundles(lines)
        np.testing.assert_array_equal(near[0], [True, True, False, False, False])
        np.testing.assert_array_equal(scores[0], [30, 54])
        rotated, _ = bundles(lines[:, :, ::-1])
        np.testing.assert_allclose(scores, rotated)

    def test_no_edges(self):
        masks = RegionLines(
            np.zeros((16, 16), int), np.ones((1, 3)), np.zeros((1, 32768))
        ).masks(np.zeros((64, 64, 3), np.uint8))
        self.assertFalse(any(m.any() for m in masks.values()))

    def test_cross_region_line_excluded(self):
        labels = np.zeros((16, 16), int)
        labels[:, 8:] = 1
        with patch(
            "normal_parts.region_lines.cv.createLineSegmentDetector"
        ) as detector:
            detector.return_value.detect.return_value = (
                np.float32([[1, 4, 60, 4], [5, 6, 25, 6]]),
            )
            lines, ids = segments(np.zeros((64, 64, 3), np.uint8), labels)
        self.assertEqual(len(lines), 1)
        self.assertEqual(ids.tolist(), [0])

    def test_only_local_group_detects_pair(self):
        model = RegionLines(
            np.zeros((16, 16), int),
            np.array([[32, 45, 50], [100, 150, 100]]),
            np.zeros((2, 32768)),
        )
        lines = np.float32([[[3, 5], [30, 5]], [[29, 10], [4, 10]]])
        scores, near = bundles(lines)
        with patch.object(
            model,
            "groups",
            return_value=[(0, lines, np.column_stack((scores, np.zeros(2))), near)],
        ):
            masks = model.masks(np.zeros((64, 64, 3), np.uint8))
        self.assertFalse(masks["global"].any())
        self.assertFalse(masks["single"].any())
        self.assertTrue(masks["bundle"][5, 15])
        self.assertTrue(masks["bundle"][10, 15])

        self.assertFalse(masks["color"].any())
        self.assertIs(model.refine(None, masks["bundle"]), masks["bundle"])

    def test_strip_rarity_depends_on_region_and_not_direction(self):
        image = np.zeros((64, 64, 3), np.uint8)
        image[:, 32:] = 255
        labels = np.int32([[0, 1]])
        lookup = color_model(image[None], labels)
        image[12, :32] = 255
        line = np.float32([[[3, 10], [28, 10]]])
        score = color_score(image, line, lookup[0])
        self.assertGreater(score[0], 0)
        np.testing.assert_allclose(score, color_score(image, line[:, ::-1], lookup[0]))
        self.assertEqual(
            color_score(image, line + np.float32([32, 0]), lookup[1])[0], 0
        )


class RegionLineArchiveTests(unittest.TestCase):
    def test_reconstruct_metrics_from_empty_mask_replacements(self):
        import json
        from pathlib import Path

        from normal_parts.evidence_context_results import verify

        root = Path(__file__).resolve().parents[1]
        base = verify(
            json.loads(
                (root / "normal_parts_evidence_context_results.json").read_text()
            ),
            root,
        )["breakfast_box"]
        runs = json.loads((root / "normal_parts_region_lines_results.json").read_text())
        self.assertEqual(base.keys(), runs.keys())
        for seed, run in runs.items():
            prior = base[seed]
            for name, changes in run["changes"].items():
                for key, (t, h, p) in changes.items():
                    self.assertEqual(prior[key], [t, 0, 0])
                    self.assertTrue(0 <= h <= min(p, t) and p > 0)
                data = prior | changes
                report = run["reports"][name]
                self.assertEqual(
                    report["clean"],
                    sum(bool(v[2]) for k, v in data.items() if k.startswith("good/")),
                )
                for group in ("combined", "structural_anomalies", "logical_anomalies"):
                    rows = np.array(
                        [
                            v
                            for k, v in data.items()
                            if group == "combined" or k.split("/")[0] in ("good", group)
                        ]
                    )
                    t, h, p = rows.T
                    metrics = report[group]
                    self.assertAlmostEqual(
                        metrics["dice"], 200 * h.sum() / (t + p).sum()
                    )
                    self.assertAlmostEqual(
                        metrics["mean"], (200 * h[t > 0] / (t + p)[t > 0]).mean()
                    )
                    self.assertEqual(metrics["misses"], np.sum((t > 0) & (h == 0)))
