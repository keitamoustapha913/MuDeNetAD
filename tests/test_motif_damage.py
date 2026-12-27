import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.motif_damage import MotifDamage, band, choose, features, locate
from normal_parts.motif_damage_results import replay


class DamageTests(unittest.TestCase):
    def test_require_interior_continuous_band(self):
        for profile in ([5, 5, 5], [2, 1, 1], [1, 1, 2], [0, 2, 0, 2, 0]):
            self.assertIsNone(band(np.array(profile), 10))
        np.testing.assert_allclose(band(np.array([1, 4, 4, 1]), 10), (6, 7.8))

    def test_features_invariant_to_rotation(self):
        z = np.random.default_rng(42).normal(size=(3, 4, 128, 18))
        np.testing.assert_allclose(
            features(z), features(np.roll(z, 17, axis=2)), atol=1e-8
        )

    def test_full_resolution_search(self):
        t = np.random.default_rng(7).integers(0, 255, (10, 10), dtype=np.uint8)
        g = np.zeros((60, 60), np.uint8)
        g[7:17, 14:24] = t
        g[40:50, 39:49] = t
        rows = locate(np.repeat(g[:, :, None], 3, axis=2), t, 2)
        self.assertEqual({tuple(x[:2]) for x in rows[:2]}, {(18.5, 11.5), (43.5, 44.5)})

    def test_guard_large_inventory_warning(self):
        self.assertIsNone(choose([10, 5, 1, 0.15], {"arc": 1}, 100))
        self.assertEqual(choose([10, 5, 1, 0.45], {"arc": 1}, 100), "arc")
        self.assertIsNone(choose([10, 5, 1, 0.90], {"arc": 1}, 100))

    def test_confirm_neural_warning(self):
        for scores in ([0, 1, 1, 0.5], [1, 0, 1, 0.5], [1, 1, -1, 0.5]):
            self.assertIsNone(choose(scores, {"arc": 1}, 0))

    def test_surplus_overrides_gap(self):
        scores = [1, 1, 1, 0.4]
        self.assertEqual(choose(scores, {"extra": 1, "arc": 1}, 0), "extra")
        self.assertIsNone(choose(scores, {"extra": 1}, 0, "guarded"))

    def test_unknown_spare_needs_stronger_evidence(self):
        model = MotifDamage(np.ones((8, 8)), 2, 3)
        model.distance = 4
        model.train_spare = 0.7
        group = np.array([True, False, True])
        np.testing.assert_array_equal(
            model.select_extra(np.array([1, 1, 3]), 0.6, group), group
        )
        self.assertFalse(model.select_extra(np.array([1, 1, 6]), 0.6, group).any())
        np.testing.assert_array_equal(
            model.select_extra(np.array([1, 1, 6]), 0.8, group), [False, False, True]
        )
        self.assertFalse(model.select_extra(np.array([6, 1, 1]), 0.8, group).any())

    def test_abstain_without_discovery(self):
        with patch("normal_parts.motif_damage.PatchSearch.learn", return_value=None):
            self.assertIsNone(MotifDamage.learn([], [], 7))

    def test_replay_preserves_prior(self):
        rows = {"a": {"x": [10, 2, 5]}}
        data = {
            "a": {"area": 10, "images": {"x": [10, [5, 1, 1, 0.4], {"arc": [7, 8]}]}}
        }
        self.assertEqual(replay(rows, data, "full")["a"]["x"], [10, 7, 8])
        self.assertEqual(rows["a"]["x"], [10, 2, 5])
