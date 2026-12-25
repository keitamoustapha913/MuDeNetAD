import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.landmark_support import (
    CenterColor,
    LandmarkSupport,
    choose_level,
    field,
    partition,
)
from normal_parts.occupancy import RepeatedLayout


class LandmarkSupportTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_partition_separates_irregular_regions_without_grid_coordinates(self):
        y, x = np.mgrid[:60, :80]
        a = (x - 14) ** 2 + (y - 18) ** 2 < 100
        b = (x - 57) ** 2 + (y - 44) ** 2 < 81
        points = np.array([[[13, 18], [57, 46]], [[16, 19], [58, 42]]])
        labels = partition(np.float32(a | b), points)
        np.testing.assert_array_equal(labels == 1, a)
        np.testing.assert_array_equal(labels == 2, b)
        self.assertIsNone(partition(np.ones_like(a, dtype="f"), points))
        points[1, 0] = [25, 18]
        self.assertIsNone(partition(np.float32(a | b), points))

    def test_level_selection_requires_both_stability_and_coverage(self):
        data = np.array([[[25, 5], [10, 10], [4, 2]], [[25, 11], [11, 10], [4, 2]]])
        self.assertEqual(choose_level(data, np.array([100, 100])), 2)
        self.assertIsNone(choose_level(data, np.array([6, 6])))
        self.assertIsNone(choose_level(data[:, :1], np.array([100, 100])))
        self.assertIsNone(choose_level(data * 0, np.array([100, 100])))

    def test_neural_color_table_reproduces_bin_centers(self):
        torch.manual_seed(7)
        net = CenterColor()
        im = np.uint8([[[4, 4, 4], [252, 252, 252], [4, 100, 252]]])
        np.testing.assert_allclose(field(net.table(), im), net.scores(im), atol=1e-6)

    def test_missing_uses_region_and_surplus_uses_foreground(self):
        z = np.array([[0, 1, 1, 1, 2, 2, 2], [0, 1, 1, 1, 2, 2, 2]])
        table = np.zeros(32**3)
        table[-1] = 1
        support = LandmarkSupport(z, table, 0.8, np.array([2, 2]))
        im = np.zeros((*z.shape, 3), np.uint8)
        im[:, 0] = 255
        im[:, 4:6] = 255
        mask, missing, extra = support.predict(im)
        self.assertEqual((missing, extra), (1, 1))
        np.testing.assert_array_equal(mask, (z == 1) | ((z == 2) & (im[:, :, 0] > 0)))
        self.assertIsNone(LandmarkSupport.learn(Mock(fixed=False), [], 0))

    def test_partial_remnant_keeps_local_damage_path(self):
        model = RepeatedLayout()
        model.vertical = False
        model.anchor = model.axes = model.boundaries = None
        model.net = Mock(return_value=torch.tensor([[[0.0, 20.0, 0.0]]]))
        model.limit = np.array([0.5, 0.5, 0.5])
        model.local = Mock()
        im = np.zeros((10, 20, 3), np.uint8)
        model.local.predict.return_value = (np.zeros(im.shape[:2]), ["local"])
        model.support = Mock()
        model.support.zones = np.ones(im.shape[:2], dtype=int)
        features = (np.zeros(im.shape[:2]), [(0, 0, 20, 10)], np.ones((1, 3)))
        with patch("normal_parts.occupancy.mass_features", return_value=features):
            model.support.observe.return_value = (None, np.array([0.4]))
            self.assertEqual(model.predict(im)[1], ["local"])
            model.support.observe.return_value = (None, np.array([0.01]))
            score, events = model.predict(im)
            self.assertTrue((score > 0.9).all())
            self.assertEqual(events, ["absent"])
            self.assertEqual(model.predict(im, relations=False)[1], ["local"])

    def test_follow_moves_only_the_empty_region(self):
        from normal_parts.landmark_support import follow

        zones = np.zeros((36, 75), np.int32)
        zones[5:30, 4:29] = 1
        zones[5:30, 44:69] = 2
        shifted = np.roll(zones, 3, axis=1)
        result = follow(np.float32(shifted > 0), zones, np.array([True, False]))
        expected = np.zeros_like(zones, bool)
        expected[4:31, 6:33] = True
        np.testing.assert_array_equal(result, expected)
        merged = follow(np.ones_like(zones), zones, np.array([True, False]))
        np.testing.assert_array_equal(merged, np.roll(expected, -3, axis=1))

    def test_one_surplus_can_still_be_local_damage(self):
        model = RepeatedLayout()
        model.vertical = False
        model.anchor = model.axes = model.boundaries = None
        model.net = Mock(
            return_value=torch.tensor([[[20.0, 0.0, 0.0], [20.0, 0.0, 0.0]]])
        )
        model.limit = np.array([0.5, 0.5, 0.5])
        model.local = Mock()
        im = np.zeros((10, 20, 3), np.uint8)
        model.local.predict.return_value = (np.zeros(im.shape[:2]), ["local"])
        model.support = Mock()
        model.follow_support = True
        model.support.zones = np.ones(im.shape[:2], dtype=int)
        model.support.zones[:, 10:] = 2
        fg = np.zeros(im.shape[:2], bool)
        fg[4:7, :] = True
        model.support.vacant.return_value = np.zeros_like(fg)
        features = (fg, [(0, 0, 10, 10), (10, 0, 10, 10)], np.ones((2, 3)))
        with patch("normal_parts.occupancy.mass_features", return_value=features):
            model.support.observe.return_value = (fg, np.array([2.0, 1.0]))
            self.assertEqual(model.predict(im)[1], ["local"])
            model.support.observe.return_value = (fg, np.array([2.0, 2.0]))
            score, events = model.predict(im)
            np.testing.assert_array_equal(score > 0.9, fg)
            self.assertEqual(events, ["repeated_surplus"])
