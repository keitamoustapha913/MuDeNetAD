import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.component_context import ComponentContext
from normal_parts.component_context_check import expected
from normal_parts.component_replay import references
from normal_parts.logical_scan_results import summarize
from normal_parts.part_contrast import PartContrast


class ComponentTests(unittest.TestCase):
    def test_nonmobile_pass_through(self):
        contrast = Mock(spec=PartContrast)
        contrast.prior = Mock()
        contrast.prior.prior.logical.route = "repeated"
        original = Mock(prior=contrast)
        original.predict.return_value = np.eye(10, dtype=bool)
        with patch(
            "normal_parts.component_context.AxisRefinement.learn", return_value=original
        ):
            model = ComponentContext.learn(None, None)
            self.assertIsNone(model.interior)
            self.assertIs(model.predict(None), original.predict.return_value)

    def test_complete_replay(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_component_context_results.json").read_text()
        )
        old = references(root)
        fresh = expected(root)
        self.assertEqual(set(runs), set(fresh))
        self.assertEqual(len(fresh), 5)
        for product, pairs in fresh.items():
            self.assertEqual(set(runs[product]), {"42", "7"})
            for seed, rows in pairs.items():
                current = summarize(rows)
                self.assertEqual(
                    runs[product][seed], {"images": len(rows), "report": current}
                )
                if product == "screw_bag":
                    before = summarize(old[product][seed])
                    for name in (
                        "logical_anomalies",
                        "structural_anomalies",
                        "combined",
                    ):
                        for metric in ("dice", "mean"):
                            self.assertGreater(
                                current[name][metric], before[name][metric]
                            )
                else:
                    self.assertEqual(old[product][seed], rows)
