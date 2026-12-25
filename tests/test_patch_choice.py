import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.patch_choice import AdaptiveFallback, choose, nearby, transfer
from normal_parts.patch_choice_results import audit


class ChoiceTests(unittest.TestCase):
    def test_select_by_mean_overlap(self):
        self.assertEqual(choose([]), "core")
        self.assertEqual(choose([[50, 40, 45, 20, 25]]), "stable")
        self.assertEqual(choose([[50, 40, 100, 39, 42]]), "core")
        self.assertEqual(choose([[50, 40, 45, 40, 45]]), "core")

    def test_different_sizes_can_select_different_extents(self):
        rows = [[20, 19, 80, 18, 20]] * 4 + [[200, 180, 210, 35, 40]] * 4
        self.assertEqual(nearby(rows, 85, 21), "core")
        self.assertEqual(nearby(rows, 220, 43), "stable")
        self.assertEqual(nearby(rows, 0, 0), "core")

    def test_normal_transfer_is_deterministic(self):
        image = np.zeros((100, 200, 3), np.uint8)
        a, m = transfer(image, 255 - image, np.random.default_rng(42))
        b, n = transfer(image, 255 - image, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(m, n)
        self.assertFalse(image.any())
        self.assertGreater(a[m].mean(), a[~m].mean())

    def test_verify_nesting_and_independent_fit(self):
        first = {"limits": {"raw": 1}, "reference": [1], "trials": [[10, 5, 7, 3, 6]]}
        with self.assertRaises(ValueError):
            audit(first, first)
        with self.assertRaises(ValueError):
            audit(dict(first, trials=[], limits={}), first)

    def test_existing_prediction_keeps_priority(self):
        prior, patches = Mock(), Mock()
        mask = np.eye(2, dtype=bool)
        prior.predict.return_value = mask
        model = AdaptiveFallback(prior, patches)
        self.assertIs(model.predict(None), mask)
        patches.predict.assert_not_called()
        prior.predict.return_value = np.zeros_like(mask)
        self.assertIs(model.predict(None), patches.predict.return_value)
