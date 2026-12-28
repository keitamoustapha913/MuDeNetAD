import unittest

import numpy as np

from normal_parts import reciprocal_inventory as inventory


class InventoryTest(unittest.TestCase):
    def setUp(self):
        normal = np.zeros((40, 100), bool)
        normal[10:20, 10:20] = True
        normal[10:25, 80:90] = True
        self.normal = normal
        self.extra = normal.copy()
        self.extra[10:30, 40:60] = True

    def test_require_stable_count_and_unambiguous_ranges(self):
        self.assertIsNone(inventory.ranges([[0.2, 0.7], [0.3]]))
        self.assertIsNone(inventory.ranges([[0.1, 0.4], [0.4, 0.7]]))
        self.assertIsNone(inventory.ranges([[], []]))
        self.assertIsNone(inventory.ranges([[0.3, 0.8]]))

    def test_largest_can_be_the_surplus_object(self):
        limits = inventory.ranges([[0.1, 0.8], [0.2, 0.9]])
        changes = inventory.surplus(self.extra, 40, limits)
        self.assertTrue(changes["size"][15, 15])
        self.assertTrue(changes["position"][15, 50])
        self.assertEqual(changes["position"].sum(), 400)

    def test_ambiguous_match_does_not_override_warning(self):
        limits = inventory.ranges([[0.1, 0.6], [0.5, 0.9]])
        self.assertNotIn("position", inventory.surplus(self.extra, 40, limits))

    def test_axis_and_distractor_handling(self):
        def predict(raw):
            return {"model": raw.T}

        with_noise = self.normal.copy()
        with_noise[5:7, 5:7] = True
        results = inventory.compare(
            [self.normal.T, with_noise.T],
            [with_noise.T, self.extra.T],
            True,
            {"model": 40},
            predict,
        )
        changes = results["position_model"]
        self.assertEqual(list(changes), [1])
        np.testing.assert_array_equal(changes[1], (self.extra ^ self.normal).T)

    def test_inconsistent_validation_disables_model(self):
        results = inventory.compare(
            [self.normal, self.extra],
            [self.extra],
            False,
            {"a": 40},
            lambda raw: {"a": raw},
        )
        self.assertEqual(results, {})
