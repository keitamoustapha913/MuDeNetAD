import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.weak_texture import WeakTexture
from normal_parts.weak_texture_results import verify


class TextureTests(unittest.TestCase):
    def test_empty_only(self):
        model = WeakTexture(Mock(), Mock())
        prior = np.eye(4, dtype=bool)
        self.assertIs(model.refine(None, prior), prior)
        model.wave.predict.assert_not_called()
        empty = np.zeros_like(prior)
        model.wave.predict.return_value = prior
        self.assertIs(model.refine(None, empty), prior)
        model.copied.predict.assert_not_called()
        model.wave.predict.return_value = None
        model.copied.predict.return_value = prior
        self.assertIs(model.refine(None, empty), prior)
        model.copied.predict.return_value = None
        self.assertIs(model.refine(None, empty), empty)

    def test_archive(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads((root / "normal_parts_weak_texture_results.json").read_text())
        for s, report in verify(runs, root)["screw_bag"].items():
            current = report["wave_copy_fallback"]
            self.assertEqual(current["clean"], {"42": 3, "7": 4}[s])
            stats = current["structural_anomalies"]
            self.assertEqual(stats["misses"], {"42": 11, "7": 12}[s])
            self.assertAlmostEqual(
                stats["dice"], {"42": 81.50, "7": 80.45}[s], places=2
            )
            for other in ("color", "wave_copy_priority"):
                for metric in ("dice", "mean"):
                    self.assertGreater(
                        stats[metric], report[other]["structural_anomalies"][metric]
                    )
        runs["screw_bag"]["7"]["images"]["good/081"]["copy"][1] = 1
        with self.assertRaisesRegex(ValueError, "Invalid counts"):
            verify(runs, root)
