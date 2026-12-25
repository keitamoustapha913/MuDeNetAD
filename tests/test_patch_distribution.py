import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.patch_distribution import PatchPair, select
from normal_parts.patch_distribution_results import verify


class PatchTests(unittest.TestCase):
    def test_require_both_scales_for_moderate_expansion(self):
        small = {"peak": 3, "wide": 110}
        large = {"peak": 3, "tight": 100, "wide": 160}
        self.assertEqual(select(90, small, large, (1, 1)), "small_wide")
        self.assertEqual(select(90, small, large, (1, 2)), "prior")
        self.assertEqual(select(90, dict(small, wide=160), large, (1, 1)), "prior")
        self.assertEqual(select(20, small, large, (1, 2)), "large_tight")
        self.assertEqual(select(0, small, large, (1, 2)), "large_wide")

    def test_apply_masks(self):
        fine, coarse = Mock(limit=1), Mock(limit=1)
        full = np.ones((10, 10), bool)
        small = np.eye(10, dtype=bool)
        fine.masks.return_value = ({"wide": full, "tight": small}, 3)
        coarse.masks.return_value = ({"wide": full, "tight": full}, 3)
        self.assertIs(PatchPair(fine, coarse).refine(None, small), full)

    def test_both_seeds(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_patch_distribution_results.json").read_text()
        )
        for report in verify(runs, root)["screw_bag"].values():
            old, new = report["base"], report["paired"]
            self.assertEqual(old["clean"], new["clean"])
            self.assertEqual(old["logical_anomalies"], new["logical_anomalies"])
            for metric in ("dice", "mean"):
                self.assertGreater(
                    new["structural_anomalies"][metric],
                    old["structural_anomalies"][metric],
                )
        del runs["screw_bag"]["42"]["9"]
        with self.assertRaisesRegex(ValueError, "scale comparison"):
            verify(runs, root)
