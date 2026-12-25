import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.embedding_extent import (
    MaterialNeighborhood,
    NeighborhoodContext,
    around,
)
from normal_parts.embedding_extent_results import baseline, combine, compact, restore
from normal_parts.logical_scan_results import summarize
from normal_parts.region_embedding import Distribution, RegionEmbedding, segment


class NeighborhoodTests(unittest.TestCase):
    def test_constant_region_is_finite(self):
        sites = np.ones((25, 25), bool)
        model = Distribution.learn(np.ones((100, 3), "f"), sites, 42)
        self.assertTrue(np.isfinite(model.fields(np.ones((25, 25, 3), "f"))).all())

    def test_region_excludes_other_material(self):
        rng = np.random.default_rng(42)
        sites = np.zeros((32, 32), bool)
        sites[:, :16] = True
        model = Distribution.learn(rng.standard_normal((400, 3)).astype("f"), sites, 7)
        x = rng.standard_normal((32, 32, 3)).astype("f")
        before = model.fields(x)
        x[~sites] = 100
        np.testing.assert_array_equal(before, model.fields(x))
        self.assertFalse(before[~sites].any())
        self.assertTrue(np.all(before[:, :, ::2] <= before[:, :, 1::2] + 1e-5))

    def test_merged_control_uses_identical_patches(self):
        origin = Mock(active=True, variable=np.array([True, True]))
        origin.labels = np.indices((6, 6))[1] // 3
        rng = np.random.default_rng(42)
        images = rng.integers(0, 255, (4, 24, 24, 3), dtype=np.uint8)
        with patch.object(Distribution, "learn", wraps=Distribution.learn) as learn:
            for merge in (False, True):
                RegionEmbedding.learn(
                    origin, images[:3], images[3:], 42, "texture", merge=merge
                )
            left, right, both = [call.args[0] for call in learn.call_args_list]
            np.testing.assert_array_equal(np.vstack([left, right]), both)

    def test_mask_requires_connected_seed(self):
        x = np.zeros((12, 12), "f")
        x[1:4, 1:4] = 0.7
        x[8:11, 8:11] = 0.7
        self.assertFalse(segment(x, x.shape, 0.55).any())
        x[1, 2] = 1.01
        expected = around(x > 0.55, (1, 2))
        np.testing.assert_array_equal(segment(x, x.shape, 0.55), expected)
        self.assertEqual(expected.sum(), 9)

    def test_precedence(self):
        prior, small, broad = Mock(), Mock(), Mock()
        branch = MaterialNeighborhood(small, broad)
        detector = NeighborhoodContext(prior, branch)
        mask = np.eye(10, dtype=bool)
        image = np.zeros((10, 10, 3))
        prior.predict.return_value = mask
        self.assertIs(detector.predict(image), mask)
        small.masks.assert_not_called()
        prior.predict.return_value = np.zeros_like(mask)
        small.masks.return_value = {"all_0_0.55": mask}
        self.assertIs(detector.predict(image), mask)
        broad.masks.assert_not_called()
        small.masks.return_value = {}
        broad.masks.return_value = {"all_peak_0.35": mask}
        self.assertIs(detector.predict(image), mask)

    def test_bad_coverage_or_replacement(self):
        with self.assertRaises(ValueError):
            compact({"images": {}}, {"image": [12, 0, 0]})
        with self.assertRaises(ValueError):
            restore({"image": [12, 5, 8]}, {"changes": {"image": {"x": [8, 12]}}}, "x")

    def test_saved_controls(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads(
            (root / "normal_parts_embedding_extent_results.json").read_text()
        )
        prior = baseline(root)
        self.assertEqual(data.keys(), prior.keys())
        for name, pairs in prior.items():
            for seed, rows in pairs.items():
                record = data[name][seed]
                before = summarize(rows)
                if name == "breakfast_box":
                    assembled = combine(rows, record["controls"])
                    self.assertEqual(assembled, rows | record["selected"]["changes"])
                    for rule in ("pooled", "merge", "selected"):
                        item = record[rule]
                        self.assertEqual(
                            summarize(rows | item["changes"]), item["report"]
                        )
                    after = summarize(assembled)
                    self.assertEqual(before["clean"], after["clean"])
                    self.assertEqual(
                        before["logical_anomalies"], after["logical_anomalies"]
                    )
                    for metric in ("dice", "mean"):
                        for group in ("combined", "structural_anomalies"):
                            self.assertGreater(
                                after[group][metric], before[group][metric]
                            )
                    self.assertEqual(
                        after["structural_anomalies"]["misses"],
                        {"42": 22, "7": 28}[seed],
                    )
                else:
                    self.assertIsNone(record)
                    after = before
                for group in ("combined", "logical_anomalies", "structural_anomalies"):
                    self.assertTrue(after[group]["passed"])
