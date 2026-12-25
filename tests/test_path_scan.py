import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.path_scan import PathScan
from normal_parts.path_scan_results import METHODS, audit, verify
from normal_parts.path_surface import PathSurface, features, follow


class TestPathScan(unittest.TestCase):
    def test_follow_remains_connected_across_clutter(self):
        target = np.array([2, 2, 3, 4, 5, 5])
        scores = np.zeros((12, len(target)))
        scores[target, np.arange(len(target))] = 1
        scores[11, 2] = 3
        np.testing.assert_array_equal(follow(scores), target)

    def test_follow_cannot_teleport_across_gap(self):
        scores = np.eye(9)[:, [0, 0, 8, 8, 8, 8]]
        self.assertLessEqual(np.abs(np.diff(follow(scores))).max(), 2)

    def test_context_uses_only_inner_columns(self):
        gap = Mock()
        gap.section = slice(5, 9)
        gap.span.bounds = (4, 10)
        values = np.arange(6, dtype=float)
        colors = np.repeat(values[:, None], 3, 1)
        colors[[0, -1]] = 100
        med, confidence, sections = features(
            (None, None, colors, values / 5, None, colors[:, None]), gap
        )
        np.testing.assert_allclose(med, 2.5)
        self.assertAlmostEqual(confidence, 0.5)
        np.testing.assert_allclose(sections[:, :3], 5)
        np.testing.assert_allclose(sections[:, 3:], colors[1:-1])

    def test_path_needs_two_plausible_endpoints(self):
        surface = PathSurface(None, None, None, None, None, (10.0, 20.0))
        row = np.array([[0, 0, 1], [15, 0, 1], [100, 100, -1]])
        self.assertTrue(surface.supported(row))
        self.assertTrue(surface.supported(row[[1, 0, 2]]))
        row[1, 2] = -1
        self.assertFalse(surface.supported(row))
        row[1] = [4, 0, 1]
        self.assertFalse(surface.supported(row))
        row[1] = [21, 0, 1]
        self.assertFalse(surface.supported(row))

    def test_other_routes_unchanged(self):
        prior = Mock()
        prior.predict.return_value = np.eye(5, dtype=bool)
        self.assertIs(PathScan(prior, None).predict(None), prior.predict.return_value)

    def test_whole_path_priority_needs_both_texture_checks(self):
        old = np.eye(5, dtype=bool)
        new = ~old
        prior = Mock()
        prior.predict.return_value = old
        prior.scan.detector.locate.return_value = (
            np.array([[0, 0], [10, 0], [0, 2]]),
            np.ones(3),
        )
        surface = Mock()
        surface.gap.width = 2
        model = PathScan(prior, surface)
        surface.masks.return_value = {"whole": old, "relaxed": new}
        self.assertIs(model.predict(None), old)
        surface.masks.return_value = {"whole": new, "relaxed": new}
        self.assertIs(model.predict(None), new)
        surface.supported.return_value = False
        self.assertIs(model.predict(None), old)

    def test_fill_cannot_replace_prior_local_alarm(self):
        masks = {m: [2, 1, 1] for m in METHODS}
        masks["fill"] = [2, 2, 2]
        with self.assertRaisesRegex(ValueError, "Inconsistent fallback"):
            audit(
                {
                    "distances": [10, 20],
                    "width": 10,
                    "limits": [5, 0.7, 100],
                    "images": {"a": masks},
                },
                {"images": {"a": {"local": masks["prior"]}}},
            )

    def test_source_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads((root / "normal_parts_path_scan_results.json").read_text())
        name = "splicing_connectors"
        reports = verify(runs, root)[name]
        self.assertEqual(set(reports), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs[name][seed]["images"]), 312)
            for k, masks in runs[name][seed]["images"].items():
                if not k.startswith("structural_anomalies/"):
                    self.assertEqual(masks["prior"], masks["continuous"])
            for group in ("combined", "logical_anomalies"):
                self.assertTrue(report["continuous"][group]["passed"])
            for m in ("dice", "mean"):
                self.assertGreater(
                    report["continuous"]["structural_anomalies"][m],
                    report["prior"]["structural_anomalies"][m],
                )
