import unittest

import numpy as np
import torch

from normal_parts import shared_dense_fleck as model


class FleckTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((64, 64, 3), 25, "B")

    def test_constant_chroma_is_not_texture(self):
        self.image[:, :, 2] = 100
        np.testing.assert_array_equal(model.field(self.image), 0)
        self.image[::2, :, 2] = 40
        self.assertGreater(model.field(self.image).max(), 0)

    def test_empty_region_does_not_select_background(self):
        mask, mass = model.region(np.zeros((8, 8), "f"))
        self.assertFalse(mask.any())
        self.assertEqual(mass, 0)

    def test_connected_mass_outvotes_isolated_peak(self):
        field = np.zeros((10, 10), "f")
        field[1:4, 1:4] = 2
        field[8, 8] = 7
        mask, mass = model.region(field, 1)
        self.assertEqual(mass, 9)
        self.assertEqual(mask.sum(), 9)
        self.assertFalse(mask[8, 8])

    def test_brightness_uses_local_object_and_background(self):
        self.image[20:40, 20:40] = 80
        rough = np.zeros((64, 64), bool)
        rough[10:50, 10:50] = True
        pred = model.direct(self.image, rough)
        self.assertTrue(pred[30, 30])
        self.assertFalse(pred[14, 14])

    def test_training_rows_reproducible_without_mutation(self):
        before = self.image.copy()
        a = model.examples([self.image], 42)
        np.testing.assert_array_equal(self.image, before)
        np.testing.assert_array_equal(a, model.examples([self.image], 42))
        self.assertEqual(a.shape, (1152, 19))
        self.assertEqual(set(a[:, -1]), {0, 1})

    def test_refinement_stays_near_proposal_and_preserves_rng(self):
        state = torch.get_rng_state()
        net = model.fit(model.examples([self.image]), 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        mask = np.zeros((64, 64), bool)
        self.assertFalse(model.refine(net, self.image, mask).any())
        mask[24, 24] = True
        pred = model.refine(net, self.image, mask)
        self.assertFalse(pred[:20].any())
        self.assertFalse(pred[:, 29:].any())
