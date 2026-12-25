import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.mobile_context import MobileContext
from normal_parts.mobile_context_results import audit, verify


class MobileContextTests(unittest.TestCase):
    def test_pass_through(self):
        prior = Mock()
        prior.predict.return_value = np.eye(5, dtype=bool)
        model = MobileContext(prior, Mock(), None, None, None)
        self.assertIs(model.predict(None), prior.predict.return_value)

    def test_stage_changes_fail_replay(self):
        with self.assertRaisesRegex(ValueError, "prediction counts"):
            audit({"images": {"a": {"full": [1, 1, 1]}}}, {"full": {"a": [1, 1, 2]}})

    def test_replay(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_mobile_context_results.json").read_text()
        )
        reports = verify(runs, root)["screw_bag"]
        self.assertEqual(set(reports), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs["screw_bag"][seed]["images"]), 341)
            for name in ("logical_anomalies", "structural_anomalies", "combined"):
                for metric in ("dice", "mean"):
                    self.assertGreater(
                        report["full"][name][metric], report["prior"][name][metric]
                    )
            self.assertEqual(report["full"]["clean"], report["prior"]["clean"])
