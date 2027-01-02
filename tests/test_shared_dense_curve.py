import unittest

import numpy as np
import torch

from normal_parts import shared_dense_curve as model


class BendTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((49, 88), "B")
        self.x[23:26, 45:81] = 90
        self.bounds = (45, 81)

    def test_dark_gap_stops_at_divider(self):
        self.x[:, 48:72] = 0
        self.x[:, 72:] = 150
        self.assertEqual(model.gap(self.x, self.bounds), (24, 48))
        mask = model.gap_mask(self.x, self.bounds)
        self.assertEqual(mask.sum(), 120)
        self.assertTrue(mask[24, 48:72].all())
        self.assertFalse(mask[:, 72:].any())

    def test_intact_and_empty_paths(self):
        self.assertFalse(model.gap_mask(self.x, self.bounds).any())
        self.assertEqual(model.gap(self.x * 0, self.bounds), (35, 46))
        self.assertEqual(model.departure(self.x * 0, self.bounds), 0)

    def test_centerline_ignores_detached_material(self):
        self.x[2:8, 51:65] = 100
        self.assertAlmostEqual(model.departure(self.x, self.bounds), 0, places=5)
        for k in range(20):
            self.x[:, 60 + k] = np.roll(self.x[:, 60 + k], int((k / 6) ** 2))
        self.assertGreater(model.departure(self.x, self.bounds), 0.5)

    def test_training_is_repeatable_and_keeps_source(self):
        x = np.stack([self.x] * 3)
        data = model.generate(x, self.bounds, 42, n=20)
        np.testing.assert_array_equal(data, model.generate(x, self.bounds, 42, n=20))
        self.assertTrue(data[:, 1].any())
        self.assertTrue((data[:, 1].sum((1, 2)) == 0).any())
        np.testing.assert_array_equal(x[0], self.x)

    def test_prediction_in_crop_and_reproducible_rng(self):
        x = np.stack([self.x] * 3)
        data = model.generate(x, self.bounds, 7, n=16)
        state = torch.get_rng_state()
        net = model.train(data, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        p = model.predict(net, x)
        self.assertEqual(p.shape, x.shape)
        self.assertTrue((p[:, 4:44, 42:86] > 0).all())
        self.assertFalse(p[:, :, :42].any())

    def test_new_warning_needs_evidence_beyond_healthy_limit(self):
        old = np.zeros_like(self.x, bool)
        args = ([np.eye(2, 3)], self.bounds, np.array([125]), np.array([90]))
        self.assertIsNone(model.select(old, *args, 90, 600))
        self.assertEqual(model.select(old, *args, 89, 600), 0)

    def test_protect_large_or_distant_warnings(self):
        args = ([np.eye(2, 3)], self.bounds, np.array([140]), np.array([0]), 10, 600)
        old = np.zeros_like(self.x, bool)
        old[21:27, 55:75] = True
        self.assertEqual(model.select(old, *args), 0)
        self.assertIsNone(model.select(old[:, ::-1], *args))
        self.assertIsNone(model.select(~old, *args))
