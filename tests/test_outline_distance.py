import json
import unittest
from pathlib import Path

import numpy as np

from normal_parts.outline_distance import OutlineDistance, distance
from normal_parts.outline_distance_results import verify


class OutlineTests(unittest.TestCase):
    def test_distance_sign_and_degenerate_fit(self):
        image = np.zeros((96, 96, 3), "uint8")
        image[20:76, 20:76] = 100
        field = distance(image, 10)
        self.assertLess(field[0, 0], 0)
        self.assertGreater(field[12, 12], 0)
        self.assertIsNone(OutlineDistance.learn([image] * 8, [image]))

    def test_synthetic_gap(self):
        images = np.zeros((9, 96, 96, 3), "uint8")
        for i, image in enumerate(images):
            image[16:80, 16 + i : 76 + i] = 160
        model = OutlineDistance.learn(images, images[:2], rank=1)
        damaged = images[4].copy()
        damaged[36:60, 36:60] = 0
        self.assertTrue(model.masks(damaged)["depth"][48, 48])
        self.assertFalse(model.masks(images[4])["depth"].any())

    def test_rank_comparison(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_outline_distance_results.json").read_text()
        )
        for report in verify(runs, root)["screw_bag"].values():
            base = report["base"]
            updated = report["4_depth"]
            self.assertEqual(base["logical_anomalies"], updated["logical_anomalies"])
            self.assertGreater(
                updated["structural_anomalies"]["dice"],
                base["structural_anomalies"]["dice"],
            )
        del runs["screw_bag"]["6"]
        with self.assertRaisesRegex(ValueError, "rank comparison"):
            verify(runs, root)
