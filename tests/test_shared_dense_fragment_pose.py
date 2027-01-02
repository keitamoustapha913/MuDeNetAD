import unittest

import numpy as np
import torch

from normal_parts import shared_dense_fragment_pose as model


class FragmentPoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template = np.zeros((41, 41), "f")
        cls.template[18:23, 10:31] = 1
        cls.template[15:26, 26:31] = 1
        cls.bank, cls.desc = model.dictionary(cls.template)

    def test_dictionary_recovers_partial_shape(self):
        scores, gain = model.matches(self.bank[[0, -1]], self.bank)
        self.assertAlmostEqual(scores[0, 0], 1, places=5)
        self.assertGreater(gain[0], 0)
        self.assertAlmostEqual(gain[1], 0, places=5)

    def test_zero_foreground(self):
        self.assertEqual(list(model.observations(np.zeros((40, 40), bool))), [])
        scores, gain = model.matches(np.zeros((1, 1089), "f"), self.bank)
        self.assertFalse(scores.any())
        self.assertFalse(gain.any())

    def test_transform_centers_on_full_image(self):
        center = np.array([32, 19])
        mat = np.array([[1.0, 0.0, -4], [0.0, 1.0, -4]])
        result = model.transform(center, mat) @ np.array([20, 20, 1])
        np.testing.assert_allclose(result, 2 * center + 0.5)

    def test_project_only_missing_side(self):
        center = np.array([32, 32])
        mat = np.array([[1.0, 0.0, -4], [0.0, 1.0, -4]])
        p = model.project(self.template, center, (mat, 20, 1), (128, 128))
        q = model.project(self.template, center, (mat, 20, -1), (128, 128))
        self.assertTrue(p.any() and q.any())
        self.assertLess(np.where(p)[1].max(), np.where(q)[1].min())

    def test_only_intact_fit_rejected(self):
        with self.assertRaises(ValueError):
            model.choices(np.arange(len(self.desc)), self.desc, None, None, None)

    def test_views_are_paired_and_training_preserves_rng(self):
        mask = np.zeros((80, 80), bool)
        mask[35:42, 32:50] = True
        gray = np.zeros((160, 160), "B")
        gray[73:78, 101:130] = 100
        crops = np.stack(list(model.views(gray, mask)))
        self.assertEqual(crops.shape, (2, 41, 54))
        self.assertTrue(crops.any())
        state = torch.get_rng_state()
        net = model.train(crops, 42, steps=2)
        self.assertFalse(net.training)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
