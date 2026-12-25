import json
import unittest
from pathlib import Path

import numpy as np

from normal_parts.conditional_color import ConditionalColor, comparable, statistics
from normal_parts.conditional_color_results import verify


class ColorTests(unittest.TestCase):
    def test_constant_and_missing_bins(self):
        image = np.full((32, 32, 3), (30, 32, 39), np.uint8)
        mu, cov = statistics([image])
        np.testing.assert_allclose(mu, np.tile([-2, 7], (256, 1)))
        self.assertTrue((np.linalg.eigvalsh(cov) > 0).all())
        model = ConditionalColor.learn([image], [image], 42, neural=False)
        self.assertFalse(model.masks(image)["wide"].any())
        image[8:24, 8:24, 2] += 40
        support = np.zeros(image.shape[:2], bool)
        masks = model.masks(image, support)
        self.assertTrue(masks["direction"][16, 16])
        self.assertFalse(masks["supported"].any())
        support[16, 16] = True
        self.assertTrue(model.masks(image, support)["supported"][16, 16])

    def test_strict_area_guard(self):
        self.assertEqual(
            [comparable(10, x) for x in [5, 6, 19, 20]], [False, True, True, False]
        )
        self.assertFalse(comparable(0, 1))

    def test_archive(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_conditional_color_results.json").read_text()
        )
        for s, report in verify(runs, root)["screw_bag"].items():
            old = report["prior"]
            new = report["neural_supported_guarded"]
            self.assertEqual(new["logical_anomalies"], old["logical_anomalies"])
            self.assertEqual(new["clean"], old["clean"])
            self.assertAlmostEqual(
                new["structural_anomalies"]["dice"],
                {"42": 80.77, "7": 80.22}[s],
                places=2,
            )
            self.assertGreater(
                new["structural_anomalies"]["mean"], old["structural_anomalies"]["mean"]
            )
        runs["screw_bag"]["42"]["limits"]["direct"]["wide"] = float("nan")
        with self.assertRaisesRegex(ValueError, "calibration"):
            verify(runs, root)
