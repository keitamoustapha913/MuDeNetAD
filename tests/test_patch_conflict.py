import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.patch_conflict import fit, patches, score
from normal_parts.patch_conflict_results import compare, load_records
from normal_parts.patch_difference import difference


class TestPatchConflict(unittest.TestCase):
    def test_difference_control(self):
        image = np.zeros((80, 96, 3), "B")
        self.assertEqual(difference(patches(image, 2)).max(), 0)
        image[40:44, 48:52] = 128
        self.assertGreater(difference(patches(image, 2))[10, 12], 0)

    def test_patch_and_neighbor_coordinates(self):
        image = np.zeros((80, 96, 3), "B")
        image[40:44, 48:52] = 128
        image[40:44, 56:60] = 192
        near = patches(image, 2)
        far = patches(image, 6)
        self.assertEqual(near.shape, (20, 24, 20))
        np.testing.assert_array_equal(near[10, 12, 17:], 0)
        np.testing.assert_array_equal(near[10, 12, 5:8], 1)
        np.testing.assert_array_equal(far[10, 12, 5:8], -2)

    def test_fit_learns_color_consistency(self):
        rng = np.random.default_rng(42)
        colors = rng.uniform(-1, 1, (64, 64, 3)).astype("f")
        train = np.concatenate([np.zeros((64, 64, 2), "f"), *([colors] * 6)], axis=2)
        state = torch.get_rng_state()
        model = fit(train, 7, steps=180)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        changed = train.copy()
        changed[:, :, 17:] += 1
        self.assertGreater(score(model, changed).mean(), score(model, train).mean() + 1)

    def test_compare_ratios_without_overwriting(self):
        def run(limit, score, area):
            return {
                "limit": limit,
                "images": {k: [score, 6, [[1, 2], [2, area]]] for k in ["a", "b"]},
            }

        a = run(4, 5, 3)
        b = run(2, 4, 5)
        records = {"2": {"42": a, "7": a}, "6": {"42": b, "7": a}}
        base = {"a": (6, [(0, 0)]), "b": (6, [(3, 4)])}
        partners = {d: {"13": a, "91": a} for d in records}
        rows = compare(base, records, 42, partners)
        self.assertEqual(rows["a"][1][-2], [2, 5])
        self.assertEqual(rows["a"][1][-3], [2, 3])
        self.assertEqual(rows["a"][1][-1], (0, 0))
        self.assertEqual(rows["b"][1], [(3, 4)] * 7)
        partners["6"]["13"] = b
        self.assertEqual(compare(base, records, 42, partners)["a"][1][-1], [2, 5])
        self.assertEqual(compare(base, records, 7, partners)["a"][1][-1], (0, 0))
        with self.assertRaises(ValueError):
            compare(base, records, 42, records)
        with self.assertRaises(ValueError):
            compare(base, {"2": records["2"]}, 42, partners)

    def test_duplicate_product(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "data.jsonl"
            p.write_text('{"one": {}}\n' * 2)
            with self.assertRaises(ValueError):
                load_records(p)
