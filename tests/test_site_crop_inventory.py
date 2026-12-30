import unittest

import numpy as np
import torch

from normal_parts import site_crop_inventory as crops


class CropInventoryTests(unittest.TestCase):
    def test_learns_which_type_is_less_common_and_ignores_weak_surplus(self):
        normal = np.array([[8, -6, -2], [-3, 7, -4], [-3, -4, 9]])
        test = np.array([[9, -1, 8], [9, 1, -1], [9, 9, 9]])
        rows = np.vstack([normal, normal, test])
        for sign in [1, -1]:
            proposals = crops.surplus(sign * rows, 3, 6)
            self.assertEqual(list(proposals), [0])
            np.testing.assert_array_equal(proposals[0], [True, False, True])

    def test_validation_must_confirm_the_mixture(self):
        rows = np.array([[8, -6, -2], [9, 10, -4], [-3, 11, 9]])
        self.assertEqual(crops.surplus(rows, 1, 2), {})
        self.assertEqual(crops.surplus(np.ones_like(rows), 1, 2), {})

    def test_localization_uses_detected_centers_and_recurring_support(self):
        area = np.ones((7, 13), bool)
        area[0] = False
        centers = np.array([[2, 3], [6, 3], [10, 3]])
        mask = crops.outline(area, centers, np.array([True, False, True]))
        self.assertTrue(mask[3, 2] and mask[3, 10])
        self.assertFalse(mask[3, 6] or mask[0].any())

    def test_fit_does_not_change_rng_and_scores_are_permutation_equivariant(self):
        x = np.random.default_rng(42).integers(
            0, 256, (3, 3, 48, 48, 3), dtype=np.uint8
        )
        state = torch.get_rng_state()
        net = crops.fit(x, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_allclose(
            crops.scores(net, x)[:, ::-1],
            crops.scores(net, x[:, ::-1].copy()),
            atol=1e-6,
        )
