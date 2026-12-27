import unittest

import numpy as np

from normal_parts.site_mix import composition, describe, partition
from normal_parts.site_mix_results import apply


class MixTest(unittest.TestCase):
    def test_features(self):
        image = np.zeros((321, 640, 3), np.uint8)
        self.assertEqual(describe(image).shape, (64, 64, 12))

    def test_partition_separates_distinct_location_signals(self):
        z = np.zeros((60, 60, 6), "f")
        for i in range(6):
            z[:, i * 10 : (i + 1) * 10, i] = 1
        masks = partition(z, 42)
        self.assertEqual(len(masks), 6)
        np.testing.assert_array_equal(np.sum(masks, axis=0), 1)

    def test_missing_ingredient_is_more_unusual_than_normal(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(64, 16, 16, 3)).astype("f")
        x[:, :8] += 20
        query = x[:2].copy()
        query[1, :8] -= 20
        mask = np.ones((16, 16), bool)
        scores = composition(x, query, mask, 7)
        self.assertGreater(scores[1, 0], scores[0, 0])
        np.testing.assert_allclose(
            scores[:1], composition(x, query[:1], mask, 7), rtol=1.0e-5
        )

    def test_two_seeds_and_prior(self):
        old = {"x": {"a": [10, 0, 0], "b": [10, 3, 7]}}
        rec = {
            "n": 2,
            "keys": ["a", "b"],
            "images": {k: {"42_0": [8, 10]} for k in "ab"},
            "scores": {"42": np.full((4, 4), 2.0), "7": np.ones((4, 4))},
        }
        args = old, {"x": rec}, "42", 0
        self.assertEqual(apply(*args, both=True), old)
        self.assertEqual(apply(*args)["x"], {"a": [10, 8, 10], "b": [10, 3, 7]})

    def test_constant_region_does_not_invent_mixture(self):
        x = np.ones((20, 16, 16, 3), "f")
        np.testing.assert_array_equal(
            composition(x, x[:2], np.ones((16, 16), bool), 42), 0
        )

    def test_stronger_region_requires_both_warnings(self):
        from normal_parts.site_mix import choose

        a = np.array([1.5, 2.0, 3.0, 1.7])
        b = np.array([5.0, 1.0, 2.0, 1.9])
        np.testing.assert_array_equal(choose(a, b), [0, 0, 42, 7])
        with self.assertRaises(ValueError):
            choose(a, b[:2])

    def test_mobile_and_fixed_inventory_keep_previous_outputs(self):
        from normal_parts.site_mix_results import spatial

        old = {n: {"a": [10, 0, 0]} for n in ("x", "y", "z")}
        rec = {
            "n": 2,
            "keys": ["a"],
            "images": {"a": {"42_0": [8, 10], "7_0": [6, 8]}},
            "scores": {"42": np.full((3, 4), 2.0), "7": np.full((3, 4), 1.9)},
        }
        discovery = {
            n: [{"separation": s, "validation": 1, "stable": stable}]
            for n, s, stable in [("x", 0.5, 0), ("y", 2, 0), ("z", 2, 1)]
        }
        out = spatial(old, dict.fromkeys(old, rec), discovery)
        self.assertEqual(out["x"]["a"], [10, 8, 10])
        self.assertEqual(out["y"], old["y"])
        self.assertEqual(out["z"], old["z"])
