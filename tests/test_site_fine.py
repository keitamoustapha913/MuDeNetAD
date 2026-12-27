import unittest

import numpy as np

from normal_parts.grid_context import describe
from normal_parts.site_fine import fine, strength
from normal_parts.site_fine_results import refine


class FineTest(unittest.TestCase):
    def test_same_patch_channels(self):
        image = np.zeros((192, 192, 3), np.uint8)
        image[:6, :6] = [60, 90, 120]
        self.assertEqual(describe(image).shape, (16, 16, 6))
        x = fine(image)
        self.assertEqual(x.shape, (32, 32, 6))
        np.testing.assert_array_equal(x[0, 0], [60, 90, 120, 0, 0, 0])
        np.testing.assert_array_equal(x[1:, 1:], 0)

    def test_contiguous_score(self):
        grid = np.zeros((2, 6, 6))
        grid[0, :3, :3] = 1
        grid[1, ::2, ::2] = 1
        np.testing.assert_allclose(strength(grid), [[1, 1, 0.25], [1, 4 / 9, 0.25]])

    def test_frozen_inventory_and_scene(self):
        old = {
            n: {"a": [10, 0, 0], "b": [10, 10, 100], "c": [10, 2, 10]}
            for n in ("x", "y")
        }
        record = {
            "n": 2,
            "keys": ["a", "b", "c"],
            "scores": {"m": [[0], [1], [2], [3], [4]]},
            "images": {k: {"m": [4, 8]} for k in "abc"},
        }
        args = (
            old,
            {"x": 100, "y": 100},
            {"x": [{"separation": 1}], "y": [{"separation": 2}]},
            {"x": record, "y": record},
            "m",
        )
        fixed = refine(*args)
        self.assertEqual(fixed["y"], old["y"])
        self.assertEqual(
            fixed["x"], {"a": [10, 0, 0], "b": [10, 10, 100], "c": [10, 4, 8]}
        )
        added = refine(*args, ("m", 0), replace=False)
        self.assertEqual(
            added["x"], {"a": [10, 4, 8], "b": [10, 10, 100], "c": [10, 2, 10]}
        )

    def test_supplement_all_products_preserves_existing_warnings(self):
        from normal_parts.site_fine import supplement

        grids = np.ones((5, 6, 6), dtype="f")
        grids[3:] *= 2
        old = [
            np.zeros((12, 12), bool),
            np.eye(12, dtype=bool),
            np.zeros((12, 12), bool),
        ]
        result = list(supplement(old, grids, 2, 1))
        self.assertFalse(result[0].any())
        np.testing.assert_array_equal(result[1], old[1])
        self.assertTrue(result[2].all())
        with self.assertRaises(ValueError):
            list(supplement(old, grids, 1, 1))

    def test_coarse_scores_match_full_evidence(self):
        from normal_parts.site_fine import coarse_scores
        from normal_parts.site_match import prepare
        from normal_parts.site_scale import scans, standardize

        rng = np.random.default_rng(16)
        x = rng.normal(size=(45, 8, 8, 6)).astype("f")
        (real, _), query = prepare(x[:36], x[36:])
        expected = scans(standardize(real[..., 0], query[..., 0]))[:, 1]
        np.testing.assert_allclose(coarse_scores(x[:36], x[36:]), expected, atol=1.0e-6)

    def test_confirmation_matches_by_key_and_rejects_ties(self):
        from normal_parts.site_fine_results import consensus

        prior = {"x": {"a": [10, 0, 0], "b": [10, 0, 0]}}
        proposed = {"x": {"a": [10, 3, 7], "b": [10, 4, 8]}}
        record = {
            "n": 2,
            "keys": ["b", "a"],
            "scores": {"postlocal": [[0, 1], [0, 2], [0, 2], [0, 3]]},
        }
        self.assertEqual(
            consensus(prior, proposed, {"x": record}),
            {"x": {"a": [10, 3, 7], "b": [10, 0, 0]}},
        )
        record["keys"] = ["b", "c"]
        with self.assertRaises(ValueError):
            consensus(prior, proposed, {"x": record})
