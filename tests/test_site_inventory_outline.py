import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_inventory import Inventory


class InventoryOutlineTest(unittest.TestCase):
    @patch.object(Inventory, "_discover")
    @patch("normal_parts.site_inventory.OutlineInspector.learn")
    def test_select_learned_outline_for_empty_warning(self, learn, discover):
        base = Mock()
        discover.return_value = Inventory(base)
        outline = Mock()
        learn.return_value.models = {"learned": outline}
        model = Inventory.learn([], [], 7, outline="learned")
        image = np.zeros((20, 30, 3), np.uint8)
        prior = np.zeros((20, 30), bool)
        base.predict.return_value = prior
        gap = prior.copy()
        gap[1, 2] = True
        outline.masks.return_value = {"grow9": gap}
        self.assertIs(model.predict(image), gap)
        prior[3, 4] = True
        self.assertIs(model.predict(image), prior)
        outline.masks.assert_called_once_with(image)

    @patch.object(Inventory, "_discover")
    @patch("normal_parts.site_inventory.OutlineInspector.learn", return_value=None)
    def test_ineligible_outline_does_not_change_detector(self, learn, discover):
        discover.return_value = Inventory(Mock())
        self.assertIsNone(Inventory.learn([], [], 42, outline="stat").outline)
        with self.assertRaises(ValueError):
            Inventory.learn([], [], 42, outline="unknown")
