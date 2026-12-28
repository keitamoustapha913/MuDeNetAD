import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.site_unassigned import (
    Unassigned,
    color_measure,
    core,
    fit_color,
    grow,
)


class UnassignedTests(unittest.TestCase):
    def setUp(self):
        self.material = np.zeros((80, 90), "B")
        self.material[10:30, 10:30] = 1
        self.field = self.material.astype("f")
        self.field[50:65, 50:65] = 1
        self.field[40:42, 5:80] = 1

    def test_interior_suppresses_divider_and_excludes_inventory(self):
        score, mask = core(self.material, 1, self.field, 0.5)
        self.assertGreater(score, 0)
        self.assertTrue(mask[55, 55])
        self.assertFalse(mask[40, 50])
        self.assertFalse(mask[15, 15])
        score, mask = core(self.material, 1, self.material, 0.5)
        self.assertEqual(score, 0)
        self.assertFalse(mask.any())

    def test_expand_only_connected_weak_regions(self):
        _, mask = core(self.material, 1, self.field, 0.5)
        self.field[55:60, 65:72] = 0.4
        self.field[55:60, 8:15] = 0.4
        enlarged = grow(self.material, 1, self.field, 0.5, mask)
        self.assertTrue(enlarged[56, 70])
        self.assertFalse(enlarged[56, 10])

    def test_channel_order_comes_from_samples(self):
        image = np.zeros((1, 48, 48, 3), "B")
        image[0, 16:32, :, 1] = 10
        image[0, 32:, :, 1] = 200
        image[0, :, :, 0] = 5
        mass = SimpleNamespace(weights=np.ones(512), threshold=0.5)
        high, low, _ = fit_color(mass, image)
        self.assertEqual((high, low), (1, 2))
        self.assertLess(color_measure(image, 1, 0)[0, 0, 0], 0)
        self.assertIsNone(fit_color(mass, np.zeros_like(image)))

    def test_preserve_disjoint_warning_and_reject_calibration_tie(self):
        model = Unassigned(1, 2, 0.5, 100, 0)
        mass = SimpleNamespace(typical=[1], weights=np.zeros(512), threshold=1)
        image = np.zeros((80, 90, 3), "B")
        image[50:65, 50:65, 1] = 200
        prior = self.material.astype(bool)
        prior[15:] = False
        self.assertIs(model.predict(mass, image, prior), prior)
        empty = np.zeros_like(prior)
        self.assertTrue(model.predict(mass, image, empty)[55, 55])
        model.limit = model.inspect(mass, image)[0]
        self.assertIs(model.predict(mass, image, empty), empty)
