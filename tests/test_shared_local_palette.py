import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.shared_local_palette import (
    COLORS,
    Palette,
    code,
    connected,
    options,
    samples,
)


class LocalPaletteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = np.zeros((64, 80, 3), "B")
        cls.image[:8, :10] = 255
        cls.ref = Palette.learn([cls.image])

    def test_bins_cover_full_byte_range(self):
        codes = code(self.image)
        self.assertEqual(codes[0, 0], COLORS - 1)
        self.assertEqual(codes[-1, -1], 0)

    def test_neighbor_allowed_far_color_unusual(self):
        query = np.full_like(self.image, 255)
        whole, local, common = self.ref.gaps(query)
        self.assertFalse(whole.any())
        self.assertEqual(local[15, 19], 0)
        self.assertGreater(local[16, 20], 0)
        np.testing.assert_array_equal(common, local)

    def test_crop_uses_original_coordinates(self):
        query = np.full_like(self.image, 255)
        observed = self.ref.gaps(query[9:57, 11:59], (9, 11))
        np.testing.assert_array_equal(observed, self.ref.gaps(query)[:, 9:57, 11:59])

    def test_connected_excludes_background_and_unseeded_islands(self):
        mask = np.zeros((6, 6), bool)
        mask[:2, :2] = True
        mask[4:, 4:] = True
        seeds = np.eye(6, dtype=bool)
        seeds[4:] = False
        actual = connected(mask, seeds)
        self.assertEqual(actual.sum(), 4)
        self.assertTrue(actual[:2, :2].all())

    def test_no_alarm_skips_network(self):
        model = Mock()
        outputs = dict(options(self.image, self.ref, [0, 0], {42: model}))
        model.assert_not_called()
        self.assertFalse(any(m.any() for m in outputs[42].values()))

    def test_simulation_is_repeatable(self):
        x, y = samples(self.ref, [self.image], 7)
        a, b = samples(self.ref, [self.image], 7)
        self.assertEqual(x.shape, (8, 9, 48, 48))
        self.assertTrue(torch.equal(x, a))
        self.assertTrue(torch.equal(y, b))

    def test_same_network_can_be_triggered_by_location_alone(self):
        query = np.full_like(self.image, 255)
        net = Mock(return_value=torch.ones(1, 1, 64, 80))
        result = dict(options(query, self.ref, [0, 1], {42: net}))[42]
        self.assertFalse(result["neural_whole"].any())
        self.assertTrue(result["neural_local"].all())
        np.testing.assert_array_equal(result["neural_either"], result["neural_local"])
