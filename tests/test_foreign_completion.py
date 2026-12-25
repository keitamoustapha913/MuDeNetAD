import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.foreign_completion import ForeignCompletion, fit, loose
from normal_parts.foreign_completion_results import audit, verify


class ForeignTests(unittest.TestCase):
    def test_require_coherent_region(self):
        mask = np.eye(5, dtype=bool)
        self.assertIsNone(fit(None, None, mask))

    def test_preserve_when_no_excess(self):
        mask = np.eye(5, dtype=bool)
        self.assertIs(loose(None, None, mask, np.zeros_like(mask)), mask)

    def test_other_routes_unchanged(self):
        prior = Mock(model=None)
        prior.predict.return_value = np.eye(2, dtype=bool)
        self.assertIs(
            ForeignCompletion(prior).predict(None), prior.predict.return_value
        )

    def test_empty_stays_empty(self):
        prior = Mock()
        prior.predict.return_value = np.zeros((3, 3), bool)
        self.assertFalse(ForeignCompletion(prior).predict(None).any())

    def test_reject_adding_alarm(self):
        row = {"prior": [1, 0, 0], "shape": [1, 1, 1], "loose": [1, 1, 1]}
        params = {"span": [10, 20], "calibration": [9, 40]}
        with self.assertRaisesRegex(ValueError, "Added alarm"):
            audit(
                dict(params, images={"a": row}),
                dict(params, images={"a": {"neural": row["prior"]}}),
            )

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_foreign_completion_results.json").read_text()
        )
        for pairs in verify(runs, root).values():
            for report in pairs.values():
                new, old = report["loose"], report["prior"]
                self.assertEqual(new["logical_anomalies"], old["logical_anomalies"])
                self.assertEqual(new["clean"], 0)
                for key in ("dice", "mean"):
                    self.assertGreater(
                        new["structural_anomalies"][key],
                        old["structural_anomalies"][key],
                    )
