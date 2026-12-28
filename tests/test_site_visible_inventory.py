import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.peak_set import Population
from normal_parts.site_visible_inventory import VisibleInventory


class VisibleInventoryTests(unittest.TestCase):
    def test_no_population_or_mobile_population_declines(self):
        images = np.zeros((8, 48, 48, 3), "B")
        with patch(
            "normal_parts.site_visible_inventory.discover",
            return_value=Population(3, 2, 1, 0.8),
        ):
            self.assertIsNone(VisibleInventory.learn(images, images, 42))
        with (
            patch(
                "normal_parts.site_visible_inventory.discover",
                return_value=Population(3, 2, 1, 1.2),
            ),
            patch("normal_parts.site_visible_inventory.positions", return_value=None),
        ):
            self.assertIsNone(VisibleInventory.learn(images, images, 42))

    def test_occupancy_alarm_takes_priority(self):
        prior = np.eye(10, dtype=bool)
        mass = Mock()
        mass.predict.return_value = prior
        model = VisibleInventory(mass, Mock())
        self.assertIs(model.predict(None), prior)
        model.detail.predict.assert_not_called()

    def test_visible_detail_survives_covered_neighbor(self):
        image = np.zeros((40, 60, 3), "B")
        image[:10] = 255
        mass = Mock()
        mass.predict.return_value = np.zeros((40, 60), bool)
        mass.weights = np.zeros(512)
        mass.weights[-1] = 1.0
        mass.threshold = 0.5
        model = VisibleInventory(mass, Mock())
        detail = np.zeros_like(mass.predict.return_value)
        detail[:10, 10:20] = True
        detail[20:30, 10:20] = True
        model.detail.predict.return_value = detail
        actual = model.predict(image)
        self.assertEqual(actual.sum(), 100)
        self.assertTrue(actual[20:30, 10:20].all())
