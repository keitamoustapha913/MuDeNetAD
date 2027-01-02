import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_housing as house


class HousingTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((64, 64, 3), 160, "B")
        self.image[20:40, 20:40] = [34, 72, 235]

    def test_reflection_and_inverse_pose(self):
        box = np.array([32, 32, 12, 16, 0])
        left = house.sample(self.image, box, 0, (10, 12))
        right = house.sample(self.image, box, 1, (10, 12))
        np.testing.assert_array_equal(left, right[:, ::-1])
        for angle in [0, 18, -23]:
            box[4] = angle
            for side in [0, 1]:
                frame = house.frame(box, side, (10, 12))
                np.testing.assert_allclose(frame @ [10, 12, 1], box[:2])
                self.assertAlmostEqual(np.linalg.det(frame[:, :2]), 1 - 2 * side)

    def test_registration_recovers_translation(self):
        moved = np.roll(self.image, 3, axis=1)
        aligned, mat = house.align(moved, self.image)
        self.assertAlmostEqual(mat[0, 2], 3, delta=0.2)
        np.testing.assert_array_equal(aligned[10:50, 10:50], self.image[10:50, 10:50])

    def test_no_registration_and_missing_contrast(self):
        blank = np.zeros_like(self.image)
        for ref in [None, blank]:
            patch, mat = house.align(blank, ref)
            np.testing.assert_array_equal(patch, blank)
            np.testing.assert_array_equal(mat, np.eye(2, 3))

    def test_neighborhood_tolerates_shift_but_not_interior_change(self):
        ref = house.reference([self.image, self.image])
        shifted = np.roll(self.image, 2, axis=1)
        self.assertEqual(house.signal(shifted, ref)[1].max(), 0)
        damaged = self.image.copy()
        damaged[25:35, 25:35] = 0
        self.assertGreater(house.signal(damaged, ref)[1].max(), 5)

    def test_growth_needs_a_connected_warning(self):
        seeds = np.zeros((16, 16), bool)
        seeds[3, 3] = True
        region = np.zeros_like(seeds)
        region[4:6, 4:6] = True
        region[10:, 10:] = True
        result = house.grow(seeds, region)
        self.assertEqual(result.sum(), 5)
        self.assertFalse(result[10:].any())
        self.assertFalse(house.grow(np.zeros_like(seeds), region).any())

    def test_unrelated_network_activation_is_excluded(self):
        ref = house.reference([self.image])
        with patch.object(
            house, "neural", return_value=np.full(self.image.shape[:2], 3, "f")
        ):
            masks = house.masks(self.image, ref, None, np.ones(5))
        self.assertTrue(masks["neural"].any())
        self.assertFalse(masks["joint"].any())

    def test_empty_input_and_prior(self):
        self.assertIsNone(house.Housing.learn([], [], 42))
        model = house.Housing(None, (), np.array([]), [], [], None, np.ones(5))
        prior = np.eye(64, dtype=bool)
        for result in model.options(self.image, prior).values():
            np.testing.assert_array_equal(result, prior)

    def test_training_is_repeatable_and_keeps_rng_state(self):
        ref = house.reference([self.image])
        state = torch.get_rng_state()

        def run():
            net = house.train([(0, self.image)], [ref], 42)
            return house.neural(self.image, ref, net)

        np.testing.assert_array_equal(run(), run())
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
