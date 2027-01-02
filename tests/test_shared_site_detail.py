import unittest

import numpy as np
import torch

from normal_parts.shared_site_detail import brightness, features
from normal_parts.shared_site_edits import EditNet, edits, regions


class SiteDetailTest(unittest.TestCase):
    def test_subpixel_order_and_mean(self):
        material = np.ones((32, 32), bool)
        boxes = regions(np.zeros((32, 32), int))
        light = np.tile(np.array([[0, 1], [2, 3]], "f"), (1, 32, 32))
        fine = features(material, boxes, light, "fine")
        mean = features(material, boxes, light, "mean")
        control = features(material, boxes, light, "control")
        np.testing.assert_array_equal(fine[0, :, 3, 4], [1, 0, 1, 2, 3])
        np.testing.assert_array_equal(mean[0, :, 3, 4], [1, 1.5, 1.5, 1.5, 1.5])
        np.testing.assert_array_equal(control[0, :, 3, 4], [1, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            features(material, boxes, light, "unknown")

    def test_neighbor_excluded_before_resize(self):
        ids = np.array([[0, 1], [0, 0]])
        image = np.zeros((4, 4, 3), "B")
        image[:2, 2:] = 255
        patches = brightness(image, regions(ids))
        self.assertFalse(patches[0].any())
        self.assertTrue((patches[1] == 1).all())

    def test_edit_stream_is_identical(self):
        bank = torch.zeros(6, 32, 32)
        bank[:, 7:23, 6:26] = 1
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            original = EditNet()
            a, kind, truth = edits(bank, 48)
            torch.manual_seed(7)
            expanded = EditNet(5)
            b, labels, expected = edits(bank[:, None].repeat(1, 5, 1, 1), 48)
        torch.testing.assert_close(kind, labels)
        torch.testing.assert_close(truth, expected)
        torch.testing.assert_close(b, a.expand_as(b))
        torch.testing.assert_close(original(a), expanded(b))

    def test_blank_and_partial_edit_remove_brightness(self):
        bank = torch.ones(3, 5, 32, 32)
        bank[:, 1:] *= -0.25
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            observed, kind, _ = edits(bank, 64)
        self.assertFalse(observed[kind == 1].any())
        self.assertTrue((kind == 3).any())
        torch.testing.assert_close(observed[:, 1], -0.25 * observed[:, 0])

    def test_foreground_preserves_only_occupied_brightness(self):
        material = np.zeros((32, 32), bool)
        material[1:5] = True
        boxes = regions(np.zeros((32, 32), int))
        light = np.ones((1, 64, 64), "f")
        value = features(material, boxes, light, "foreground")
        np.testing.assert_array_equal(value, np.broadcast_to(material, value.shape))
