import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_tip_context as tips


class TipTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:49, :106]
        self.grid = np.stack([x * 2, y + 25], 2).astype("f")
        self.image = np.zeros((100, 225, 3), "B")
        self.expected = np.array([57, 85])
        self.span = SimpleNamespace(limits=(self.expected, 7, 0), dense=None)
        self.pair = np.array([[[15, 20], [100, 20]], [[10, 70], [140, 70]]], float)

    def test_strong_response_for_repeating_extension(self):
        z = self.image.copy()
        z[:, :, 1] = (130 + 80 * np.cos(2 * np.pi * np.arange(225) / 5)).astype("B")
        self.assertGreater(tips.continuation(z, self.grid, self.expected, 5).mean(), 5)
        self.assertFalse(
            tips.continuation(self.image, self.grid, self.expected, 5).any()
        )

    def test_single_row_is_insufficient(self):
        v = np.zeros(49)
        v[10] = 10
        self.assertIsNone(
            tips.extension_mask(self.image.shape[:2], self.grid, 53, self.expected, v)
        )

    def test_extension_follows_axis_and_stops_at_learned_length(self):
        v = np.zeros(49)
        v[10:30] = 10
        m = tips.extension_mask(self.image.shape[:2], self.grid, 53, self.expected, v)
        self.assertTrue(m[40, 107] and m[40, 170])
        self.assertFalse(m[40, 175] or m[65, 120])

    def test_blank_image_has_no_roughness(self):
        model = SimpleNamespace(
            boundary=np.ones(self.image.shape[:2], bool),
            population=SimpleNamespace(count=0),
        )
        f = tips.roughness(self.image, [], model, self.pair, self.expected)
        self.assertFalse(f.any())

    def test_distant_roughness_does_not_link_to_endpoint(self):
        f = np.zeros(self.image.shape[:2])
        f[50, 210] = 1
        self.assertIsNone(tips.anchor_mask(self.image, f, self.pair, self.expected))

    def test_ordinary_pair_preserves_prediction(self):
        with patch.object(
            tips.extent_dense, "observe", return_value=(None, self.expected, None)
        ):
            for area in [0, 100]:
                self.assertFalse(
                    tips.predict(
                        self.image, [], None, self.span, 5, self.expected, (2, 5), area
                    )
                )

    def test_no_inventory_needs_no_files(self):
        out = tips.extend(None, {42: {"joint_boundary": [1]}}, {}, {}, {})
        self.assertEqual(out[42], {key: [1] for key in tips.METHODS})
