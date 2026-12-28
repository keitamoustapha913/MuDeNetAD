import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_inventory as inventory
from normal_parts.bridge import Bridge, ends, measure
from normal_parts.site_border_link import BorderLink, BorderResponse, reach


class BorderTests(unittest.TestCase):
    def test_learn_achromatic_interior_and_preserve_rng(self):
        images = np.zeros((8, 64, 96, 3), np.uint8)
        images[:, 16:48, 24:72] = 192
        before = torch.get_rng_state()
        response = BorderResponse.learn(images, 42)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        field = response(images[0])
        self.assertGreater(field[32, 48], field[0, 0])

    def test_centered_response_ignores_equal_channel_shifts(self):
        images = np.zeros((8, 64, 96, 3), np.uint8)
        images[:, 16:48, 24:72] = [32, 96, 208]
        field = BorderResponse.learn(images, 42, centered=True, cap=4)
        scores = field(np.uint8([[[32, 96, 208], [48, 112, 224], [128, 128, 128]]]))
        self.assertEqual(scores[0, 0], scores[0, 1])
        self.assertGreater(scores[0, 0], scores[0, 2])

    def test_same_response_for_supports_and_span(self):
        im = np.zeros((81, 180, 3), np.uint8)
        im[20:60, 10:40] = im[20:60, 140:170] = 200
        im[38:43, 40:140] = 190
        bridge = Bridge()
        bridge.axis = 0
        bridge.response = lambda im: im[..., 0]
        bridge.cut = 128
        boxes = ends(im, 128, bridge.response)
        self.assertEqual(len(boxes), 2)
        mask, points, _ = measure(im, boxes, 128, bridge.response)
        self.assertTrue(mask.any())
        np.testing.assert_array_equal(points, [40, 40])
        np.testing.assert_array_equal(reach(bridge, im), [65, 65])
        bridge.axis = 1
        np.testing.assert_array_equal(reach(bridge, im.transpose(1, 0, 2)), [65, 65])

    def test_only_bilateral_loss_triggers_whole_image(self):
        bridge = Bridge()
        bridge.options = lambda im: {}
        model = BorderLink(bridge, np.array([20, 22]))
        im = np.zeros((20, 60, 3), np.uint8)
        with patch(
            "normal_parts.site_border_link.reach",
            side_effect=[np.array([0, 22]), np.array([19, 21])],
        ):
            self.assertFalse(model.predict(im).any())
            output = model.options(im)
            self.assertFalse(output["link_local"].any())
            self.assertTrue(output["link"].all())

    def test_link_requires_opt_in_and_three_declines(self):
        with (
            patch.object(inventory, "weights"),
            patch.object(
                inventory.VisibleInventory, "learn_from_mass", return_value=None
            ),
            patch.object(inventory.MobileInventory, "learn", return_value=(None, {})),
            patch.object(inventory.MaterialCodes, "learn", return_value=None),
            patch.object(BorderLink, "learn") as fit,
        ):
            self.assertIsNone(inventory.Inventory.learn("a", "b", 7))
            fit.assert_not_called()
            model = inventory.Inventory.learn("a", "b", 7, link=True)
            fit.assert_called_once_with("a", "b", 7)
            self.assertIs(model.model, fit.return_value)
