import unittest

import numpy as np
import torch

from normal_parts import site_material_inserts as inserts


class MaterialInsertTest(unittest.TestCase):
    def setUp(self):
        self.cell = np.zeros((80, 96), bool)
        self.cell[8:72, 14:86] = True
        self.images = np.full((3, 80, 96, 3), 120, "B")

    def test_coordinates_are_relative_to_discovered_region(self):
        coords = inserts.coordinates(self.cell)
        np.testing.assert_allclose(coords[:, self.cell].mean(1), 0, atol=1e-5)
        np.testing.assert_allclose(coords[:, self.cell].std(1), 1, atol=1e-5)
        shifted = inserts.coordinates(np.roll(self.cell, 5, axis=1))
        np.testing.assert_allclose(coords[:, :, :-5], shifted[:, :, 5:])

    def test_training_is_repeatable_and_does_not_modify_source(self):
        state = torch.random.get_rng_state()
        model = inserts.fit(self.images, self.cell, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        other = inserts.fit(self.images, self.cell, 42, steps=2)
        self.assertTrue((self.images == 120).all())
        scores = inserts.predict(model, self.images, self.cell)
        np.testing.assert_array_equal(
            scores, inserts.predict(other, self.images, self.cell)
        )
        self.assertFalse(scores[:, ~self.cell].any())

    def test_small_region_declines_training(self):
        self.assertIsNone(
            inserts.fit(self.images, np.zeros_like(self.cell), 42, steps=1)
        )

    def test_calibration_rejects_repeated_normal_response(self):
        train = np.zeros((3, *self.cell.shape), "f")
        train[:, 20:35, 20:35] = 0.85
        val = np.zeros_like(train)
        val[0, 50:53, 40:43] = 0.95
        test = val.copy()
        test[1, 20:35, 20:35] = 1
        test[2, 35:45, 50:60] = 0.9
        test[2, 35:45, 60:63] = 0.3
        test[2, 25:30, 40:45] = 0.3
        changes = dict(
            inserts.proposals([train, val, test], self.cell, self.cell.shape)
        )
        self.assertEqual(list(changes), [2])
        self.assertTrue(changes[2][37, 61])
        self.assertFalse(changes[2][26, 41])

    def test_query_cannot_raise_another_photos_threshold(self):
        ref = np.zeros((1, *self.cell.shape), "f")
        test = np.zeros((2, *self.cell.shape), "f")
        test[0, 30:36, 30:36] = 0.9
        first = dict(inserts.proposals([ref, ref, test], self.cell, self.cell.shape))
        test[1] = 1
        second = dict(inserts.proposals([ref, ref, test], self.cell, self.cell.shape))
        np.testing.assert_array_equal(first[0], second[0])
