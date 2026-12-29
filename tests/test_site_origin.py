import unittest

import numpy as np
import torch

from normal_parts.site_origin import Origin, centers, departures, fit, localize, texture


class OriginTests(unittest.TestCase):
    def test_constant_intensity_has_no_texture(self):
        for value in (0, 100, 220):
            x = np.full((48, 64, 3), value, "B")
            np.testing.assert_allclose(texture(x), 0, atol=1e-5)

    def test_growth_requires_peak_and_respects_boundary(self):
        field = np.zeros((10, 20), "f")
        field[2:4, 2:15] = 3
        field[2, 2] = 6
        field[7, 7] = 4
        mask = np.ones_like(field, bool)
        mask[:, 10:] = False
        expected = np.zeros_like(mask)
        expected[2:4, 2:10] = True
        np.testing.assert_array_equal(localize(field, mask, 5), expected)
        self.assertFalse(localize(field, mask, 6).any())
        self.assertIs(Origin(None, [], None).predict(None, expected), expected)

    def test_fit_and_map_on_odd_sized_photo(self):
        residual = np.random.default_rng(42).standard_normal((65, 103)).astype("f")
        mask = np.ones((9, 13), bool)
        mask[:, 6:] = False
        groups = [centers(m, residual.shape) for m in (mask, ~mask)]
        for group in groups:
            self.assertTrue((group >= 8).all())
            self.assertTrue((group + 16 <= residual.shape).all())
        state = torch.random.get_rng_state()
        net = fit([residual], groups, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        fields = departures(net, residual, mask.shape, 2)
        self.assertEqual(len(fields), 2)
        for f in fields:
            self.assertEqual(f.shape, mask.shape)
            self.assertGreaterEqual(f.min(), 0)

    def test_direct_control_learns_healthy_limits(self):
        images = np.full((2, 128, 128, 3), 120, "B")
        mask = np.ones((16, 16), bool)
        mask[:, 8:] = False
        model = Origin.learn([(mask, 0), (~mask, 1)], images, images, 7, "direct")
        prior = np.zeros((128, 128), bool)
        self.assertFalse(model.predict(images[0], prior).any())
        image = images[0].copy()
        image[36:53:2, 30:40] = 200
        predicted = model.predict(image, prior)
        self.assertTrue(predicted.any())
        self.assertFalse(predicted[:, 64:].any())

    def test_insufficient_groups_abstain(self):
        data = np.zeros((4, 64, 64, 3), "B")
        m = np.ones((8, 8), bool)
        self.assertIsNone(Origin.learn([(m, 1)], data, data, 7))
        self.assertIsNone(Origin.learn([(m, 1), (~m, 2)], data, data, 7))
