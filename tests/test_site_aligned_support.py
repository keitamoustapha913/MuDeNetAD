import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_aligned_support import (
    AlignedSupport,
    Registration,
    components,
    contrast,
    crops,
    displacement,
    register,
)


class AlignedSupportTests(unittest.TestCase):
    def test_find_horizontal_shift_despite_local_damage(self):
        image = np.random.default_rng(42).integers(0, 255, (48, 72, 3), dtype="B")
        channels = (1, 2)
        ref = contrast(image, channels)
        for offset in (-5, 0, 6):
            moved = np.roll(image, offset, axis=1)
            moved[12:22, 23:45] = 0
            self.assertEqual(displacement(moved, ref, channels, 8), offset)

    def test_accumulate_only_connected_excess(self):
        field = np.zeros((8, 12), "f")
        field[2:4, 1:3] = 4
        field[3, 10] = 7
        weights, ids = components(field, 2)
        self.assertEqual(weights[ids[2, 1]], 8)
        self.assertEqual(weights[ids[3, 10]], 5)
        self.assertEqual(weights[0], 0)

    def test_mirrored_crops_share_orientation(self):
        tile = np.random.default_rng(7).integers(0, 255, (16, 24, 3), dtype="B")
        image = np.zeros((32, 120, 3), "B")
        image[8:24, 10:34] = tile[:, ::-1]
        image[8:24, 70:94] = tile
        bridge = SimpleNamespace(response=None, cut=1, heights=np.array([16]), depth=24)
        with patch(
            "normal_parts.site_aligned_support.ends",
            return_value=[(10, 8, 24, 16), (70, 8, 24, 16)],
        ):
            left, right = crops(image, bridge, 4)
        np.testing.assert_array_equal(left[1][4:-4, 4:-4], tile)
        np.testing.assert_array_equal(left[1], right[1])

    def test_abstain_without_reference_or_valid_registration(self):
        bridge = SimpleNamespace(pitch=12)
        self.assertIsNone(Registration.learn([], bridge))
        blank = np.zeros((24, 36, 3), "B")
        self.assertIsNone(register(blank, np.zeros(blank.shape[:2], "f"), (0, 1)))
        model = AlignedSupport(None, None, {})
        prior = np.ones((5, 5), bool)
        self.assertIs(model.predict(None, None, prior), prior)
