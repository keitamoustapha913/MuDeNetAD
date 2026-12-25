"""Checks on contrast estimation, pose and fragment selection."""

import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_inventory import SharedInventory
from normal_parts.zone_contrast import ZoneContrast, separate


class ContrastTest(unittest.TestCase):
    def setUp(self):
        self.images = np.zeros((24, 112, 112, 3), "uint8")
        self.boxes = [(0, 0, 112, 112)]
        for i, im in enumerate(self.images):
            y = 15 + (i % 4) * 24
            im[y - 6 : y + 7, 24:55] = [25, 80, 228]
            im[y - 1 : y + 2, 55:90] = [24, 55, 80]

    def test_selects_bright_part_and_attached_extension(self):
        im = self.images[0].copy()
        im[65:69, 20:24] = [12, 52, 80]
        a = separate(im, np.zeros_like(im), (2, 0, 203))
        self.assertEqual(a[15, 32, 0], 1)
        self.assertEqual(a[15, 78, 1], 1)
        self.assertFalse(a[65:69].any())
        self.assertFalse(separate(im, im, (2, 0, 203)).any())

    def test_learned_contrast_follows_channel_permutations(self):
        model = ZoneContrast.learn(self.images, self.boxes)
        reverse = ZoneContrast.learn(self.images[:, :, :, ::-1], self.boxes)
        self.assertEqual(model.channels[:2], (2, 0))
        self.assertEqual(reverse.channels[:2], (0, 2))
        self.assertIsNone(model.predict(self.images[0], 0))
        self.assertIsNone(model.predict(self.images[0] * 0, 0))
        fragment = self.images[0].copy()
        fragment[:, :42] = 0
        mask = model.predict(fragment, 0)
        self.assertIsNotNone(mask)
        np.testing.assert_array_equal(mask, reverse.predict(fragment[:, :, ::-1], 0))
        self.assertTrue(mask[15, 30])
        self.assertFalse(mask[15, 47])

    def test_neutral_or_static_material_abstains(self):
        mono = self.images.max(3, keepdims=True).repeat(3, axis=3)
        self.assertIsNone(ZoneContrast.learn(mono, self.boxes))
        self.assertIsNone(ZoneContrast.learn(self.images * 0, self.boxes))

    def test_only_confirmed_fragments_use_contrast(self):
        im = self.images[0]
        mask = im.any(2)
        model = SharedInventory.__new__(SharedInventory)
        model.mobile = None
        model.support = Mock()
        model.support.predict.return_value = (mask, 1, 0)
        model.support.observe.return_value = (mask, np.array([1.0, 0.4]))
        model.zone_completion = Mock()
        model.zone_contrast = Mock()
        model.zone_silhouette = Mock()
        model.zone_completion.predict.return_value = None
        self.assertEqual(model.predict(im)[1], ["missing"])
        model.zone_contrast.predict.assert_not_called()
        model.zone_completion.predict.return_value = mask
        model.zone_contrast.predict.return_value = ~mask
        score, events = model.predict(im)
        self.assertEqual(events, ["zone_contrast"])
        np.testing.assert_array_equal(score > 0, ~mask)
        self.assertEqual(model.zone_contrast.predict.call_args.args[1], 1)
        model.zone_silhouette.predict.assert_not_called()
