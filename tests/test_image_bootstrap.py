import json
import unittest
from pathlib import Path

import numpy as np

from normal_parts.image_bootstrap import compare, scores, weights


class BootstrapTests(unittest.TestCase):
    def test_strata_keep_original_sample_size(self):
        w = weights(8, 100, np.random.default_rng(42))
        self.assertEqual(w.shape, (100, 8))
        self.assertTrue((w.sum(1) == 8).all())
        self.assertTrue((w > 1).any())
        with self.assertRaises(ValueError):
            weights(0, 100, np.random.default_rng(42))

    def test_resample_whole_images_with_clean_false_positives(self):
        rows = [[0, 10, 0], [5, 5, 5], [0, 0, 10]]
        pooled, mean = scores(rows, np.array([[1, 1, 1], [1, 2, 0], [1, 0, 2]]))
        np.testing.assert_allclose(pooled, [1 / 3, 2 / 3, 0])
        np.testing.assert_allclose(mean, [0.5, 1, 0])

    def test_identical_models_have_zero_paired_change(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads((root / "normal_parts_stripe_results.json").read_text())[
            "runs"
        ]
        a = compare(runs, runs, draws=50)
        self.assertEqual(a, compare(runs, runs, draws=50))
        for row in a["products"]["breakfast_box"].values():
            for record in row.values():
                self.assertEqual(record["pooled_change"], [0, 0])
                self.assertEqual(record["mean_change"], [0, 0])

    def test_different_ground_truth_rejected(self):
        root = Path(__file__).resolve().parents[1]
        old = json.loads((root / "normal_parts_ring_results.json").read_text())["runs"]
        new = json.loads((root / "normal_parts_stripe_results.json").read_text())[
            "runs"
        ]
        for record in old["breakfast_box"].values():
            counts = record["counts"]
            counts["good/renamed"] = counts.pop("good/000")
        with self.assertRaisesRegex(ValueError, "Different test images"):
            compare(new, old, draws=5)
