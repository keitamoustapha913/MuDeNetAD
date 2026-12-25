import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.materials import Materials
from normal_parts.variable_regions import occupancy, regions, variation_seeds


class RegionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(42)
        self.images = np.zeros((40, 72, 108, 3), "uint8")
        self.images[:, 10:60, 10:40] = rng.integers(80, 240, (40, 50, 30, 3))
        self.images[:, 10:60, 60:90] = rng.integers(80, 240, (40, 50, 30, 3))
        self.inv = SimpleNamespace(
            centers=np.array([[25, 25], [25, 45]]), fixed=True, radius=8.0
        )

    def test_constant_background_is_excluded(self):
        self.images[:, :, :5] = 255
        points = variation_seeds(self.images, 3)
        self.assertTrue(len(points) > 2000)
        self.assertTrue(points[:, 0].min() > 5)

    def test_finds_region_without_a_landmark(self):
        parts = regions(self.images, self.inv, 42)
        self.assertEqual(len(parts), 2)
        self.assertTrue(any(p[30, 72] for p in parts))
        self.assertFalse(any(p[30, 50] for p in parts))

    def test_preserves_existing_complete_layout(self):
        self.inv.centers[1] = [70, 30]
        self.assertIsNone(regions(self.images, self.inv, 42))

    def test_unstable_held_out_region_is_rejected(self):
        self.images[1::2, :, 55:] = 0
        self.assertIsNone(regions(self.images, self.inv, 42))

    def test_free_moving_and_stationary_controls(self):
        self.inv.fixed = False
        self.assertIsNone(regions(self.images, self.inv, 42))
        self.inv.fixed = True
        self.assertIsNone(regions(self.images * 0, self.inv, 42))
        self.assertIsNone(regions(self.images[:12], self.inv, 42))

    def test_color_frequency_is_independent_of_order(self):
        table = np.ones(32**3)
        table[0] = 0
        a = occupancy(table, self.images, 3)
        b = occupancy(table, self.images[::-1], 3)
        np.testing.assert_array_equal(a, b)

    def test_provided_regions_bypass_previous_boundary_heuristic(self):
        with patch("normal_parts.materials.compartments", side_effect=AssertionError):
            self.assertIsNone(Materials.learn(self.images, regions=[]))
