import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from normal_parts.shared_field_cache import load
from normal_parts.shared_field_regions import (
    Decision,
    diagnose,
    normalize,
    regions,
    resize,
)
from normal_parts.shared_field_variation import Variation, profile, variation
from normal_parts.shared_texture_consistency import strongest


class FieldRegionTests(unittest.TestCase):
    def test_reference_excludes_query_peak_and_preserves_ties(self):
        valid = np.ones((5, 15, 20), "f")
        valid[-1, 4:7, 4:7] = 10
        valid[-2:, 8:11, 9:12] = 8
        scale, held = normalize(valid)
        self.assertEqual(scale[5, 5], 10)
        self.assertEqual(held[-1, 5, 5], 10)
        self.assertEqual(held[-1, 9, 10], 1)
        self.assertAlmostEqual(held[0, 5, 5], 0.1)
        with self.assertRaises(ValueError):
            normalize(valid[:2])

    def test_zero_field_does_not_trigger(self):
        x = np.zeros((4, 16, 24), "f")
        model = Decision(x)
        for _, _, mask, score, limits in model.candidates(x[0]):
            self.assertFalse(mask.any())
            self.assertEqual(score, 0)
            np.testing.assert_array_equal(limits, 0)

    def test_sum_reproduces_global_ranking(self):
        x = np.zeros((40, 60), "f")
        x[5:15, 5:15] = 1
        x[25:27, 25:27] = 10
        labels, scores = regions(x)
        mass, mask = strongest(x)
        self.assertEqual(mass, scores["sum"].max())
        np.testing.assert_array_equal(mask, labels == scores["sum"].argmax())
        self.assertEqual(labels[25, 25], scores["balanced"].argmax())

    def test_all_stages_at_output_resolution(self):
        labels = np.zeros((10, 20), "i")
        labels[1, 2] = 1
        labels[6, 7] = 2
        best = resize(labels == 2, (30, 60))
        for i, j, accepted, expected in [
            (1, 2, True, "outranked"),
            (6, 7, False, "rejected"),
            (6, 7, True, "hit"),
            (5, 2, True, "absent"),
        ]:
            truth = np.zeros_like(best)
            truth[i * 3 + 2, j * 3 + 2] = True
            self.assertEqual(diagnose(labels, best, accepted, truth), expected)

    def test_cache_refuses_mismatched_paths(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "product"
            np.savez(Path(folder) / "product.npz", paths=["changed.png"])
            with self.assertRaisesRegex(ValueError, "Photo list"):
                load(root, Path(folder))

    def test_log_scale_uses_other_photos(self):
        x = np.random.default_rng(42).random((7, 12, 16)).astype("f")
        _, held = variation(x)
        for i, row in enumerate(x):
            bank = np.log1p(np.delete(x, i, axis=0).astype("d"))
            mu, sd = profile(bank.sum(0), (bank**2).sum(0), len(bank))
            np.testing.assert_allclose(held[i], (np.log1p(row.astype("d")) - mu) / sd)

    def test_two_sided_detects_unusually_low_score(self):
        normal = np.ones((5, 20, 20), "f")
        model = Variation(normal)
        new = normal[0].copy()
        new[8:12, 8:12] = 0
        masks = dict(model.detect(new))
        self.assertFalse(masks["high"].any())
        self.assertEqual(masks["two_sided"].sum(), 16)
