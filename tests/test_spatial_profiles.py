import unittest

import numpy as np
import torch

from dense_compatibility import Compatibility
from spatial_profiles import Distribution, measure, profiles, project, regions


class SpatialTest(unittest.TestCase):
    def test_equal_response_functions_group_despite_different_positions(self):
        data = np.zeros((10, 12, 16, 2), "f")
        model = Compatibility(torch.zeros(2), torch.ones(2), 12 * 16)
        with torch.no_grad():
            model.position.weight.zero_()
            model.position.weight.view(12, 16, 16)[:, 8:] = 2
        values = profiles(model, data)
        self.assertEqual(values.shape, (12, 16, 128))
        np.testing.assert_array_equal(values[0, 0], values[-1, 6])
        labels = regions(values, k=2)
        self.assertTrue((labels[:, :8] == labels[0, 0]).all())
        self.assertTrue((labels[:, 8:] != labels[0, 0]).all())

    def test_quantity_shift_without_new_cell_values(self):
        rng = np.random.default_rng(42)
        labels = np.zeros((10, 20), int)
        labels[:, 10:] = 1
        images = np.zeros((40, 10, 20, 1), dtype="f")
        for image in images:
            image[:, :10, 0] = rng.permutation(np.arange(100) % 2).reshape(10, 10)
        query = images[:1].copy()
        query[:, :, :10] = 1
        ratios = measure(labels, images[:30], images[30:], query, 0)
        self.assertGreater(ratios[0, 0], 1)
        self.assertLessEqual(ratios[0, 1], 1)
        mask = project(labels, ratios[0], labels.shape)
        np.testing.assert_array_equal(mask, labels == 0)

    def test_never_triggers_on_own_calibration_images(self):
        rng = np.random.default_rng(42)
        x = rng.random((64, 12, 12, 3), dtype="f")
        labels = regions(x.mean(0))
        values = measure(labels, x[:48], x[48:], x[48:], 0.3)
        self.assertFalse((values > 1).any())
        self.assertTrue(
            np.isfinite(Distribution.fit(np.ones((8, 5))).score(np.ones((1, 5)))).all()
        )
