import json
import unittest
from pathlib import Path

import numpy as np

from normal_parts.motif_surplus import MotifSurplus, prefer_fixed, scan
from normal_parts.motif_surplus_results import verify


class MotifTests(unittest.TestCase):
    def test_abstain_without_inventory(self):
        self.assertIsNone(MotifSurplus.learn(None, []))

    def test_keep_independent_alarms(self):
        self.assertFalse(prefer_fixed(0, False, 100))
        self.assertFalse(prefer_fixed(100, False, 140))
        self.assertFalse(prefer_fixed(100, True, 50))
        self.assertFalse(prefer_fixed(100, False, 0))
        self.assertTrue(prefer_fixed(100, False, 50))

    def test_exclude_explained_parts(self):
        tile = np.random.default_rng(42).integers(0, 255, (48, 48), dtype=np.uint8)
        image = np.zeros((80, 170), np.uint8)
        image[10:58, 10:58] = tile
        image[10:58, 100:148] = tile
        score, center, width = scan(image, tile, [(33.5, 33.5, 1)], [48])
        self.assertGreater(score, 0.99)
        self.assertEqual(center, (123.5, 33.5))
        self.assertEqual(width, 48)

    def test_audit(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_motif_surplus_results.json").read_text()
        )
        for report in verify(runs, root)["screw_bag"].values():
            old, new = report["prior"], report["narrow"]
            self.assertEqual(old["clean"], new["clean"])
            self.assertGreater(report["fixed"]["clean"], new["clean"])
            for name in ("logical_anomalies", "structural_anomalies", "combined"):
                self.assertGreater(new[name]["dice"], old[name]["dice"])
        runs["screw_bag"]["7"]["limits"]["larger"] = 2
        with self.assertRaisesRegex(ValueError, "calibration"):
            verify(runs, root)
