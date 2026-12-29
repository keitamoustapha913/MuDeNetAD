import unittest

import numpy as np
import torch

from normal_parts import site_patch_location as location


class PatchLocationTest(unittest.TestCase):
    def setUp(self):
        self.region = np.ones((4, 6), bool)
        self.train = np.zeros((5, 4, 6, 2), "f")
        self.train[:, :, :3, 0] = 1

    def test_partition_predicts_a_repeatable_division(self):
        score, masks = location.partition(self.train, self.train.copy(), self.region)
        self.assertAlmostEqual(score, 1.0)
        np.testing.assert_array_equal(masks.sum(0), self.region)
        self.assertTrue(any(np.array_equal(m, self.train[0, :, :, 0]) for m in masks))

    def test_validation_can_reject_training_division(self):
        score, _ = location.partition(self.train, self.train[:, :, ::-1], self.region)
        self.assertLess(score, 0)

    def test_constant_region_is_preserved(self):
        data = np.ones_like(self.train)
        score, masks = location.partition(data, data, self.region)
        self.assertEqual(score, 0)
        self.assertIsNone(masks)

    def test_patch_inference_does_not_read_position(self):
        model = location.fit(self.train, self.region[None], 42, steps=10)
        before = torch.random.get_rng_state()
        actual = location.embed(model, self.train)
        expected = location.embed(model, self.train[:, :, ::-1].copy())
        np.testing.assert_allclose(actual[:, :, ::-1], expected)
        torch.testing.assert_close(before, torch.random.get_rng_state())

    def test_missing_patch_tail(self):
        test = self.train[:2].copy()
        test[1] = 0
        flags = location.scarcity((self.train, self.train, test), self.region[None], 7)
        np.testing.assert_array_equal(flags, [[False], [True]])
