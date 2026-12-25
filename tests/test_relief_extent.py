import unittest

import numpy as np
import torch

from normal_parts.relief_extent import connected, features, footprint, proposals


class ExtentTests(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Linear(12, 1)
        with torch.no_grad():
            self.model.weight.zero_()
            self.model.weight[0, 0] = -1
            self.model.bias.fill_(1)
        self.image = np.full((128, 128, 3), 125, np.uint8)
        self.field = np.full((64, 64), -5, "f")
        self.field[30:35, 30:35] = 1
        self.field[32, 32] = 3

    def test_shading_outside_the_core_is_included(self):
        image = np.full((4, 4, 3), 120, np.uint8)
        altered = image.copy()
        altered[1, 2, 1] -= 1
        depth = np.zeros((4, 4), "f")
        depth[1, 1] = 0.6
        actual = footprint(image, altered, depth)
        self.assertAlmostEqual(actual[1, 1], 0.6)
        self.assertEqual(actual[1, 2], 1)
        self.assertEqual(np.count_nonzero(actual), 2)
        self.assertEqual(depth[1, 2], 0)

    def test_features_use_relative_distance(self):
        data = features(self.image, self.field, (32, 32))
        self.assertEqual(data.shape, (64, 64, 12))
        self.assertEqual(data[32, 32, 0], 0)
        self.assertEqual(data[32, 32, 2], 0)
        self.assertEqual(data[32, 40, 0], 1)
        self.assertTrue((data[:, :, 3:9] == 0).all())

    def test_alarm_and_interior_are_preserved(self):
        self.field[2, 2] = 10
        self.assertIsNone(proposals(self.model, self.image, self.field, 3))
        masks = proposals(self.model, self.image, self.field, 2)
        for mask in masks.values():
            self.assertTrue(mask[32, 32])
            self.assertFalse(mask[2, 2])
        self.assertEqual(masks["base"].sum(), 25)
        self.assertGreater(masks["learned"].sum(), 25)
        np.testing.assert_array_equal(masks["union"], masks["learned"] | masks["base"])

    def test_negative_threshold_preserves_seed(self):
        self.field[32, 32] = -0.5
        self.field[self.field > 0] = -2
        for mask in proposals(self.model, self.image, self.field, -1).values():
            self.assertTrue(mask[32, 32])

    def test_connected_excludes_unrelated_regions(self):
        mask = np.eye(5, dtype=bool)
        mask[0, -1] = True
        self.assertEqual(connected(mask, (0, 0)).sum(), 5)
        self.assertFalse(connected(mask, (3, 0)).any())


class ExtentArchiveTests(unittest.TestCase):
    def test_fixed_alarms_and_metrics(self):
        import json
        from pathlib import Path

        from normal_parts.evidence_context_results import verify
        from normal_parts.logical_scan_results import summarize

        root = Path(__file__).resolve().parents[1]

        def archive(name):
            return json.loads((root / f"normal_parts_{name}_results.json").read_text())

        rows = verify(archive("evidence_context"), root)["breakfast_box"]
        lines = archive("region_lines")
        original = archive("surface_relief")
        results = archive("relief_extent")
        self.assertEqual(rows.keys(), results.keys())
        for seed, run in results.items():
            prior = rows[seed] | lines[seed]["changes"]["color"]
            held = run["synthetic"]
            self.assertEqual(held["detected"], run["footprint"]["detected"])
            self.assertEqual(held["total"], run["footprint"]["total"])
            self.assertTrue(0 < held["detected"] <= held["total"])
            self.assertTrue(all(0 <= v <= 1 for v in held["mean"].values()))
            for prefix, original_key in [("max", "single"), ("q97", "single97")]:
                base = original[seed]["changes"][original_key]
                self.assertEqual(run["changes"][prefix + "_base"], base)
                for method in (
                    "base",
                    "lower",
                    "dilate",
                    "learned",
                    "union",
                    "visible",
                ):
                    key = prefix + "_" + method
                    records = run["changes"][key]
                    self.assertEqual(records.keys(), base.keys())
                    for image, (t, h, p) in records.items():
                        self.assertEqual(prior[image], [t, 0, 0])
                        self.assertTrue(p > 0 and 0 <= h <= min(p, t))
                        if method in ("lower", "dilate", "union"):
                            _, bh, bp = base[image]
                            self.assertGreaterEqual(h, bh)
                            self.assertGreaterEqual(p - h, bp - bh)
                    self.assertEqual(summarize(prior | records), run["reports"][key])
