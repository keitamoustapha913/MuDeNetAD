import unittest

import numpy as np

from normal_parts.mobile_balance import band, features, fit, inspect, power
from normal_parts.mobile_balance_results import choose, extend


class BalanceTests(unittest.TestCase):
    def setUp(self):
        self.pts = np.array(
            [[15, 15], [35, 15], [55, 15], [15, 35], [35, 35], [55, 35]]
        )
        self.image = np.zeros((100, 140), "B")
        self.profiles = np.zeros((6, 27, 96), "f")
        self.profiles[:, 10:17] = 180
        self.limits = {
            "power": 5,
            "normal": 0.8,
            "bands": [[10, 17], [12, 18]],
            "confidence": 0.95,
        }

    def run_model(self, scores, types, energy=None):
        if energy is None:
            energy = np.zeros(6)
        return inspect(
            self.image,
            self.pts,
            self.profiles,
            np.array(scores),
            np.array(types),
            np.array(energy),
            4,
            self.limits,
            None,
        )

    def test_selects_all_interchangeable_copies(self):
        scores = [1, 1, 1, 1, 0.75, 0.1]
        typ = [-1, 1, 1, -1, 1, -1]
        mode, mask = self.run_model(scores, typ)
        self.assertEqual(mode, "extra")
        self.assertEqual(
            [bool(mask[y * 2, x * 2 + 14]) for x, y in self.pts],
            [False, True, True, False, True, False],
        )
        self.assertFalse(mask[30, 70])

    def test_periodic_texture_takes_priority(self):
        mode, mask = self.run_model(
            [1] * 5 + [0], [-1, 1, 1, -1, 1, -1], [0, 9, 0, 0, 0, 15]
        )
        self.assertEqual(mode, "texture")
        self.assertTrue(mask[30, 84])
        self.assertFalse(mask[70, 124])

    def test_rotating_profiles(self):
        rng = np.random.default_rng(42)
        x = rng.random((1, 5, 27, 96))
        shifted = np.roll(x, 13, -1)
        np.testing.assert_allclose(features(x), features(shifted), atol=1e-6)
        np.testing.assert_allclose(power(x), power(shifted))
        self.assertIsNone(band(np.zeros(27)))
        self.assertIsNone(fit(x, x, 3, 7))

    def test_uncertain_counts(self):
        self.assertEqual(
            self.run_model([0.75] * 4 + [0, 0], [-1, 1, 1, -1, 1, -1])[0], "uncertain"
        )
        self.assertEqual(
            self.run_model([1] * 4 + [0, 0], [-1, 1, 1, -1, 1, -1])[0], "normal"
        )

    def test_preserve_other_sources(self):
        typed = [[0, 80], [0, 60], [0, 0]]
        self.assertEqual(choose([0, 60], typed, "normal", [0, 0])[-1], [0, 0])
        self.assertEqual(choose([0, 55], typed, "normal", [0, 0])[-1], [0, 55])
        self.assertEqual(choose([0, 60], typed, "conflict", [1, 90])[-1], [0, 60])
        self.assertEqual(choose([0, 0], typed, "conflict", [1, 90])[-1], [1, 90])

    def test_reject_bad_mask(self):
        with self.assertRaises(ValueError):
            extend(
                {"a": (2, [[0, 0]])},
                {"images": {"a": ["normal", 2, 0, 1]}, "limits": {"agreement": 1}},
                {"images": {}},
            )

    def test_extra_of_minority_type(self):
        self.limits["expected"] = [3, 1]
        mode, mask = self.run_model([1] * 5 + [0], [-1, -1, -1, 1, 1, -1])
        self.assertEqual(mode, "extra")
        self.assertFalse(mask[30, 44])
        self.assertTrue(mask[70, 44])
        self.assertEqual(
            self.run_model([1] * 4 + [0, 0], [-1, -1, -1, 1, 1, -1])[0], "normal"
        )
        self.assertEqual(
            self.run_model([1] * 4 + [0, 0], [-1, -1, 1, 1, 1, -1])[0], "conflict"
        )

    def test_unequal_discovery(self):
        from normal_parts.inventory_mix_check import assemble
        from normal_parts.mobile_balance import learn_mix

        rng = np.random.default_rng(12)
        pool = np.array([[[-1, 1], [1, -1]]], dtype="f")
        rows = assemble(pool, np.array([[0, 1]]), (1, 2), rng, 40)
        np.testing.assert_array_equal(rows.sum(-1), 0)
        model = learn_mix(rows[:30], rows[30:], 42)
        self.assertEqual(sorted(model[2]), [1, 2])
        self.assertIsNone(learn_mix(rows[:30], np.ones_like(rows[30:]), 42))
