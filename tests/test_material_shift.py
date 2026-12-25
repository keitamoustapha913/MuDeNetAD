import json
import unittest
from pathlib import Path

import numpy as np

from normal_parts.material_shift import alter, channels, grayscale
from normal_parts.material_shift_results import verify


class MaterialTests(unittest.TestCase):
    def test_equal_brightness_preserves_color_difference(self):
        image = np.uint8([[[100, 100, 100], [113, 100, 95]]])
        self.assertTrue(np.array_equal(*grayscale(image)[0]))
        self.assertFalse(np.array_equal(*channels(image)[0]))

    def test_empty_source_abstains(self):
        image = np.zeros((96, 96, 3), "uint8")
        dest = image + 100
        out, mask = alter(image, dest, np.random.default_rng(42))
        self.assertTrue(np.array_equal(out, dest))
        self.assertFalse(mask.any())

    def test_no_additional_recovery(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_material_shift_results.json").read_text()
        )
        for report in verify(runs, root)["screw_bag"].values():
            self.assertEqual(report["base"], report["color"])
            self.assertEqual(report["attachment"], report["color_after_attachment"])
        runs["screw_bag"]["42"]["color"]["color"] = False
        with self.assertRaisesRegex(ValueError, "training control"):
            verify(runs, root)
