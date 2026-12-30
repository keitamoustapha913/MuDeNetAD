import unittest

import numpy as np
import torch

from normal_parts import site_inventory_damage as damage


class InventoryDamageTest(unittest.TestCase):
    def test_synthetic_labels_match_replacements(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            x = torch.ones((64, 1, 24, 24))
            mixed, mask = damage.corrupt(x, torch.zeros_like(x))
            torch.testing.assert_close(mixed, 1 - mask)
            self.assertTrue((mask.sum((2, 3)) == 0).any())
            self.assertTrue((mask.sum((2, 3)) > 0).any())
            self.assertTrue((mixed.sum((2, 3)) > 0).all())

    def test_cutoff_uses_first_surplus_after_sorting(self):
        rows = np.array([[8, 4, 10, 3], [6, 12, 8, 2]])
        self.assertAlmostEqual(damage.cutoff(rows, 2), 5.9)

    def test_projection_at_last_valid_peak(self):
        crop = np.ones((12, 12), "f")
        out = damage.project((40, 60), [1, 54.5, 34.5], 5, crop)
        self.assertEqual(out.sum(), 100)
        self.assertTrue(out[-10:, -10:].all())

    def test_review_requires_broad_warning_and_restored_count(self):
        prev = np.ones((40, 60), bool)
        rows = np.array([[1, 10.5, 10.5], [1, 30.5, 20.5], [1, 44.5, 30.5]])
        raw = np.array([1, -1, -1])
        scores = np.array([1, 1, -1])
        fields = np.zeros((3, 12, 12), "f")
        fields[1, :2] = 1
        kinds = [scores, scores]

        def review(broad, active):
            return damage.revised(
                prev, broad, rows, active, fields, raw, raw, 2, 5, kinds, 1
            )

        self.assertTrue(all(m is prev for m in review(False, scores)))
        self.assertTrue(all(m is prev for m in review(True, raw)))
        # Count alone accepts an incompatible pair. The type check preserves it.
        options = review(True, scores)
        self.assertEqual(options[2].sum(), 100)
        self.assertIs(options[-1], prev)
        fields[1, :8] = 1
        options = review(True, scores)
        self.assertIs(options[-2], prev)
        self.assertLess(options[-1].sum(), 100)
        self.assertGreater(options[-1].sum(), 0)

    def test_network_outputs_one_map_per_candidate(self):
        with torch.random.fork_rng(devices=[]):
            patches = np.random.default_rng(42).random((8, 5, 24, 24), dtype=np.float32)
            model = damage.fit_damage(patches, 3, 42, steps=1)
            scores, maps = damage.damage_scores(model, patches)
            self.assertEqual(scores.shape, (8, 5))
            self.assertEqual(maps.shape, (8, 5, 12, 12))
            self.assertTrue(((maps >= 0) & (maps <= 1)).all())

    def test_limit_counts_empty_structural_predictions_only(self):
        rows = np.array([[[0, 30, 0]], [[1, 70, 0]], [[0, 500, 0]], [[80, 0, 0]]])
        count, pixels, limit = damage.coverage_limit(
            rows,
            [
                "structural_anomalies",
                "structural_anomalies",
                "logical_anomalies",
                "good",
            ],
        )
        self.assertEqual((count, pixels), (1, 30))
        self.assertAlmostEqual(limit, 14000 / 170)
