import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.compact_interior import enclosed
from normal_parts.interior_net import InteriorAgreement
from normal_parts.interior_net_results import verify


class InteriorTests(unittest.TestCase):
    def test_only_enclosed_regions(self):
        template = np.zeros((48, 48), np.uint8)
        template[8:40, 12:36] = 200
        template[15:30, 18:26] = 0
        self.assertEqual(enclosed(template).sum(), 120)
        template[:20, 21] = 0
        self.assertFalse(enclosed(template).any())

    def test_require_both_predictions(self):
        neural, stats = Mock(), Mock()
        model = InteriorAgreement(neural, stats)
        empty = np.zeros((4, 4), bool)
        proposed = np.eye(4, dtype=bool)
        previous = ~proposed
        for a, b in [
            (empty, empty),
            (proposed, empty),
            (empty, proposed),
            (proposed, proposed),
        ]:
            neural.masks.return_value = {"neural": a}
            stats.masks.return_value = {"joint": b}
            np.testing.assert_array_equal(
                model.refine(None, previous),
                proposed if a.any() and b.any() else previous,
            )

    def test_disjoint_proposals_abstain(self):
        neural, stats = Mock(), Mock()
        mask = np.eye(5, dtype=bool)
        neural.masks.return_value = {"neural": mask}
        stats.masks.return_value = {"joint": ~mask}
        old = np.ones_like(mask)
        self.assertIs(InteriorAgreement(neural, stats).refine(None, old), old)

    def test_archive(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads((root / "normal_parts_interior_net_results.json").read_text())
        for report in verify(runs, root)["screw_bag"].values():
            old, new = report["prior"], report["agreement"]
            self.assertEqual(old["clean"], new["clean"])
            self.assertEqual(old["logical_anomalies"], new["logical_anomalies"])
            self.assertEqual(new, report["joint_guarded"])
            for metric in ("dice", "mean"):
                self.assertGreater(
                    new["structural_anomalies"][metric],
                    old["structural_anomalies"][metric],
                )
        del runs["screw_bag"]["42"]["network"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            verify(runs, root)
