import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.axis_refinement import AxisRefinement, fitted_line
from normal_parts.axis_refinement_results import audit, verify


class AxisRefinementTests(unittest.TestCase):
    def test_fit_uses_only_visible_segment(self):
        weights = np.eye(9, dtype=float)
        weights[:, 5:] = 0
        weights[0, 5:] = 1
        np.testing.assert_allclose(
            fitted_line(weights, np.arange(9) < 5), [1.0, 0.0], atol=1e-6
        )
        np.testing.assert_array_equal(fitted_line(weights, np.arange(9) < 2), [0, 0])

    def test_other_routes_unchanged(self):
        prior = Mock(reference=None)
        mask = np.eye(2, dtype=bool)
        prior.masks.return_value = {"prior": mask, "bend": mask}
        self.assertIs(AxisRefinement(prior).predict(None), mask)

    def test_reject_unexplained_alarm(self):
        row = {"prior": [10, 0, 0], "visible": [10, 0, 0], "aligned": [10, 3, 7]}
        params = {
            "span": [10, 20],
            "calibration": [9, 40],
            "limits": [400, 320],
            "curve": 1,
        }
        with self.assertRaisesRegex(ValueError, "Alignment added"):
            audit(
                dict(params, images={"a": row}),
                dict(params, images={"a": {"bend": row["prior"]}}),
            )

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_axis_refinement_results.json").read_text()
        )
        for pairs in verify(runs, root).values():
            for report in pairs.values():
                new, old = report["aligned"], report["prior"]
                self.assertEqual(
                    new["logical_anomalies"]["mean"], old["logical_anomalies"]["mean"]
                )
                self.assertEqual(new["clean"], 0)
                self.assertGreater(
                    new["structural_anomalies"]["dice"],
                    old["structural_anomalies"]["dice"],
                )
