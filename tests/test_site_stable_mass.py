import unittest

import numpy as np
import torch

from normal_parts.site_stable_mass import StableMass, bins, fit, histogram


class StableMassTests(unittest.TestCase):
    def test_histograms_preserve_sites_and_channel_order(self):
        image = np.array(
            [[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]], "B"
        )
        np.testing.assert_array_equal(bins(image), [[448, 56, 7, 511]])
        x = histogram(image, np.array([[1, 1, 2, 2]]))
        np.testing.assert_array_equal(x.sum(1), [2, 2])
        self.assertEqual(x[0, 448], 1)
        self.assertEqual(x[1, 448], 0)

    def test_shortage_marks_site_and_surplus_marks_material(self):
        labels = np.array([[1, 1, 1, 2, 2, 2]])
        weights = np.zeros(512)
        weights[-1] = 1
        model = StableMass(
            labels, np.array([[1, 0, 0, 0, 0, 0]], bool), weights, np.ones(2), 0.5
        )
        image = np.zeros((1, 6, 3), "B")
        image[0, 3:5] = 255
        np.testing.assert_array_equal(model.predict(image), [[0, 1, 1, 1, 1, 0]])
        image[0, 1] = 255
        image[0, 3] = 0
        self.assertFalse(model.predict(image).any())

    def test_repeated_fits_leave_random_state_unchanged(self):
        x = np.random.default_rng(42).random((8, 2, 512), dtype="f")
        state = torch.get_rng_state()
        a, b = [fit(x, x[0], 42, steps=4) for _ in range(2)]
        np.testing.assert_array_equal(a, b)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertAlmostEqual(float(a.sum()), 1, places=5)

    def test_recovers_changing_material_without_color_labels(self):
        x = np.zeros((8, 2, 512), "f")
        x[:, :, 0] = 90
        x[:, :, 511] = 10
        bg = np.zeros((2, 512), "f")
        bg[:, 0] = 100
        weights = fit(x, bg, 7, steps=80)
        self.assertGreater(weights[511], 100 * weights[0])
