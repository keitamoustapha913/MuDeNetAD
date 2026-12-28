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

    @patch.object(Inventory, "_discover")
    @patch("normal_parts.site_inventory.OutlineInspector.learn")
    def test_core_only_trims_unmodified_outline(self, learn, discover):
        base = Mock()
        discover.return_value = Inventory(base)
        outline = Mock(width=10)
        learn.return_value.models = {"stat": outline}
        image = np.zeros((15, 20, 3), np.uint8)
        prior = np.zeros(image.shape[:2], bool)
        base.predict.return_value = prior
        gap = prior.copy()
        gap[5, 2:14] = True
        outline.masks.return_value = {"grow9": gap}
        field = np.zeros_like(gap, dtype=float)
        field[5, 2] = 2
        field[5, 3:] = 1
        with (
            patch("normal_parts.site_inventory.typical_peak", return_value=1),
            patch("normal_parts.site_inventory.depth", return_value=field),
        ):
            model = Inventory.learn([], [], 7, outline="stat", outline_core=True)
            result = model.predict(image)
            self.assertEqual(result.sum(), 2)
            self.assertTrue(result[5, 2:4].all())
            model.wave_review = Mock()
            replacement = np.roll(gap, 1, axis=0)
            model.wave_review.predict.return_value = replacement
            self.assertIs(model.predict(image), replacement)
            model.wave_review = None
            field[5, 2] = 1
            self.assertIs(model.predict(image), gap)
            base.predict.return_value = gap
            field[5, 2] = 2
            self.assertIs(model.predict(image), gap)

    def test_typical_peak_resists_one_large_healthy_shift(self):
        from normal_parts.local_depth import typical_peak

        with patch(
            "normal_parts.local_depth.depth",
            side_effect=[np.array([v]) for v in [2, 1, 5]],
        ):
            self.assertEqual(typical_peak(None, range(3)), 2)
            self.assertIsNone(typical_peak(None, []))
