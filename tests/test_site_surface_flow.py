import unittest

import numpy as np
import torch

from normal_parts import site_surface_flow as review


class SurfaceFlowTests(unittest.TestCase):
    def setUp(self):
        self.part = np.zeros((80, 100), bool)
        self.part[10:70, 15:85] = True
        self.field = np.zeros((12, 14), "f")
        self.field[2:4, 2:4] = 5
        self.ridge = np.zeros_like(self.part, "f")
        self.ridge[50:60, 60:70] = 3

    def test_select_learned_region_first_and_preserve_image_position(self):
        neural, ridge, chosen = review.options(
            self.part, self.part, self.field, self.ridge, (1, 1)
        )
        self.assertIs(neural, chosen)
        self.assertTrue(neural[24, 29])
        self.assertFalse((neural & ridge).any())
        self.assertTrue(ridge[55, 65])

    def test_fallback_and_strict_healthy_ceiling(self):
        neural, ridge, chosen = review.options(
            self.part, self.part, self.field, self.ridge, (5, 2)
        )
        self.assertIsNone(neural)
        self.assertIs(ridge, chosen)
        self.assertEqual(
            review.options(self.part, self.part, self.field, self.ridge, (5, 3)),
            (None,) * 3,
        )

    def test_hidden_area_cannot_create_a_warning(self):
        self.assertEqual(
            review.options(
                self.part, np.zeros_like(self.part), self.field, self.ridge, (1, 1)
            ),
            (None,) * 3,
        )

    def test_pooling_log_compresses_outliers_and_ignores_negative_scores(self):
        mask = np.ones((15, 15), bool)
        x = np.zeros((225, 18), "f")
        x[112, 0] = 99
        x[113, 0] = -100
        out = review.response(
            (lambda z: z[:, 0], torch.zeros(18), torch.ones(18)), mask, x
        )
        self.assertAlmostEqual(float(out[7, 7]), np.log(100) / 81)
        self.assertEqual(out[0, 0], 0)
