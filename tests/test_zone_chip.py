import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.zone_chip import ZoneChip, edit, fit, footprint, response


class ChipTests(unittest.TestCase):
    def setUp(self):
        self.tile = np.zeros((41, 61, 3), np.uint8)
        self.tile[15:26, 8:53, 2] = 220
        self.channels = (2, 0, 220)
        self.model = SimpleNamespace(channels=self.channels)

    def widen(self):
        self.tile[7:34, 8:16, 2] = 220
        self.tile[7:34, 45:53, 2] = 220

    def test_require_widened_end(self):
        self.assertIsNone(footprint([self.tile], self.channels))
        self.widen()
        region = footprint([self.tile], self.channels)
        self.assertTrue(region[9, 50])
        self.assertFalse(region[:, :45].any())
        self.assertFalse(region[:, 53:].any())

    def test_synthetic_damage_preserves_center(self):
        self.widen()
        t, label = edit(self.tile, np.random.default_rng(42), self.channels)
        self.assertEqual(label, 1)
        np.testing.assert_array_equal(t[:, 25:36], self.tile[:, 25:36])
        self.assertLess(t.sum(), self.tile.sum())

    def test_reversed_frame(self):
        mat = np.array([[1.0, 0, 10], [0, 1, 20]])
        with patch("normal_parts.zone_chip.parts", return_value=[(self.tile, mat)]):
            score, (tile, affine) = response(
                None, lambda x: torch.Tensor([0, 1, 3, 4]), None
            )
        self.assertEqual(score, 3.5)
        np.testing.assert_array_equal(tile, self.tile[:, ::-1])
        np.testing.assert_array_equal(affine @ np.array([10, 20, 1]), [50, 20])

    def test_calibration_and_mapping(self):
        self.widen()
        chip = ZoneChip()
        chip.model = self.model
        chip.net = None
        chip.region = footprint([self.tile], self.channels)
        chip.limit = 1
        with patch("normal_parts.zone_chip.response", return_value=(1, None)):
            self.assertIsNone(chip.predict(self.tile))
        with patch(
            "normal_parts.zone_chip.response",
            return_value=(2, (self.tile, np.eye(2, 3))),
        ):
            np.testing.assert_array_equal(chip.predict(self.tile), chip.region > 0)

    def test_empty_training_abstains(self):
        self.assertIsNone(ZoneChip.learn(self.model, [], [], 42))

    def test_training_is_repeatable(self):
        self.widen()
        a, b = [fit([self.tile], self.channels, 7, steps=2) for _ in range(2)]
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))
