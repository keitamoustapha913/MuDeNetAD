import unittest

import numpy as np

from normal_parts import shared_patch_survival as survival


class SurvivalTests(unittest.TestCase):
    def test_intrusion_crosses_angular_seam_and_ignores_outer_wall(self):
        fields = np.zeros((2, 1, 12, 128), "B")
        fields[0, 0, 3, [-2, -1, 0, 1]] = 100
        fields[1, 0, 8:] = 255
        np.testing.assert_array_equal(survival.intrusion(fields, 12), [[100], [0]])

    def test_residual_threshold_uses_healthy_medians(self):
        self.assertEqual(survival.cutoff([[100, 4], [100, 4], [1000, 500]]), 20)

    def test_local_damage_preserves_specific_inventory_predictions(self):
        whole = np.ones((4, 4), bool)
        blank = ~whole
        damage = np.eye(4, dtype=bool)
        prior = np.fliplr(damage)
        for mask in (whole, blank, prior):
            choices = survival.select(mask, whole, None, damage, None)
            self.assertIs(choices["prior"], mask)
            self.assertIs(choices["narrow"], damage if mask is whole else mask)
            self.assertIs(choices["combined"], prior if mask is prior else damage)

    def test_no_evidence_preserves_shortage(self):
        whole = np.ones((4, 4), bool)
        for mask in survival.select(whole, whole, None, None, None).values():
            self.assertIs(mask, whole)

    def test_opening_takes_priority_over_rim_and_end(self):
        whole = np.ones((4, 4), bool)
        op = np.eye(4, dtype=bool)
        self.assertIs(survival.select(whole, whole, op, ~op, ~whole)["combined"], op)
