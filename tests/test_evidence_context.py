import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.audit import GOALS
from normal_parts.evidence_context import EvidenceContext, localized_color
from normal_parts.evidence_context_results import previous, verify
from normal_parts.evidence_sensitivity import sensitivity
from normal_parts.local_depth import constrain, scores, segment
from normal_parts.logical_scan_results import summarize


class EvidenceTests(unittest.TestCase):
    def test_only_drop_unsupported_minority(self):
        big = np.zeros((60, 60), bool)
        big[5:20, 5:20] = True
        small = np.zeros_like(big)
        small[30:40, 30:40] = True
        self.assertIsNone(localized_color(big | small, small))
        self.assertIsNone(localized_color(big | small, big | small))
        out = localized_color(big | small, big)
        self.assertTrue(out[big].all())
        self.assertFalse(out[small].any())

    def test_local_variation_changes_preferred_gap(self):
        field = np.zeros((80, 80), "f")
        field[10:20, 10:20] = 4
        field[50:60, 50:60] = 3
        spread = np.zeros_like(field)
        spread[10:20, 10:20] = 4
        values = scores(field, spread, 11)
        raw = segment(field, values["raw"][1], 11)
        scaled = segment(field, values["scaled"][1], 11)
        self.assertTrue(raw[15, 15])
        self.assertTrue(scaled[55, 55])
        self.assertFalse((raw & scaled).any())
        self.assertFalse(segment(np.zeros_like(field), (0, 0), 11).any())

    def test_trim_requires_majority(self):
        mask = np.zeros((64, 64), bool)
        mask[10:50, 10:50] = True
        field = np.full(mask.shape, -1, dtype="f")
        field[10:20, 10:20] = 2
        self.assertIs(constrain(field, mask), mask)
        field[10:42, 10:42] = 2
        self.assertEqual(constrain(field, mask).sum(), 32**2)

    def test_other_routes(self):
        prior = Mock(net=None)
        mask = np.eye(10, dtype=bool)
        prior.masks.return_value = {"prior": mask}
        with patch(
            "normal_parts.evidence_context.ContourContext.learn", return_value=prior
        ):
            model = EvidenceContext.learn(None, None)
        self.assertIs(model.predict(None), mask)

    def test_strict_targets_and_resampling(self):
        rows = {f"logical_anomalies/{i}": [10, 8, 10] for i in range(3)}
        rows["good/0"] = [0, 0, 0]
        rows["structural_anomalies/0"] = [100, 100, 100]
        report = sensitivity(rows, "logical_anomalies", draws=32)
        self.assertEqual(report["images"], 4)
        self.assertEqual(report["leave_one_out_failures"], 4)
        self.assertEqual(report["bootstrap_pass_fraction"], 0)
        self.assertEqual(report["bootstrap_95"], [80.0, 80.0])

    def test_archive(self):
        root = Path(__file__).resolve().parents[1]
        old, mobile = previous(root)
        data = json.loads(
            (root / "normal_parts_evidence_context_results.json").read_text()
        )
        rows = verify(data, root)
        self.assertEqual(len(rows), 5)
        for product, pairs in rows.items():
            self.assertEqual(pairs.keys(), {"42", "7"})
            for seed, values in pairs.items():
                current = summarize(values)
                for k, limit in GOALS.items():
                    self.assertGreater(current[k]["dice"], 100 * limit)
                if product not in mobile:
                    self.assertEqual(values, old[product][seed])
                    continue
                before = summarize(old[product][seed])
                self.assertLess(current["clean"], before["clean"])
                self.assertGreater(
                    current["structural_anomalies"]["mean"],
                    before["structural_anomalies"]["mean"],
                )
                self.assertEqual(
                    current["logical_anomalies"]["misses"],
                    before["logical_anomalies"]["misses"],
                )
