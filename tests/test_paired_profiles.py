import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.compatibility import Compatibility
from normal_parts.paired_profiles import (
    PairedProfiles,
    aligned_views,
    contrast_box,
    profiles,
)
from normal_parts.shared_inventory import SharedInventory


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((240, 240, 3), "uint8")
        self.points = np.array([[30, 60], [30, 160]], float)
        self.im[53:68, 30:180] = 220
        self.im[153:168, 30:180] = 220
        self.inventory = Mock(fixed=False, radius=20, threshold=1)
        self.inventory.model.count = 2
        self.inventory.model.locate.return_value = (self.points, np.array([3, 2, 0]))
        self.net = Mock(limit=1.0)
        self.net.identify.return_value = (np.array([1, 1]), 2)
        self.model = PairedProfiles(
            self.inventory,
            self.net,
            (55, 17, 25, 15),
            1,
            0.5,
            Compatibility({(0, 1): np.array([1, 0])}, 2),
        )

    def test_alignment_tracks_rotation(self):
        # Break the tie between mirror-image directions on a uniform strip.
        self.im[53:56, 90:155] = 0
        self.im[153:156, 90:155] = 0
        views, grid = aligned_views(self.im, self.points, 20)
        rotated = np.column_stack((self.points[:, 1], 239 - self.points[:, 0]))
        other, moved = aligned_views(np.rot90(self.im), rotated, 20)
        np.testing.assert_allclose(profiles(views), profiles(other), atol=1)
        np.testing.assert_allclose(moved[..., 1], 239 - grid[..., 0], atol=0.01)

    def test_support_follows_observed_difference(self):
        views = np.zeros((12, 2, 49, 106), "uint8")
        views[:, 1, 14:30, 40:80] = 230
        views[0, 1] = 255
        kinds = np.tile([0, 1], (12, 1))
        x, y, w, h = contrast_box(views, kinds, np.arange(12) > 0)
        self.assertLessEqual(abs(x - 40) + abs(y - 14), 4)
        self.assertLessEqual(abs(w - 40) + abs(h - 16), 8)
        self.assertIsNone(contrast_box(views * 0, kinds, np.arange(12) > 0))

    def test_two_possible_repairs(self):
        mask = self.model.predict(self.im)
        self.assertTrue(mask[60, 150] and mask[160, 150])
        self.assertFalse(mask[60, 40] or mask[110, 150])

    def test_require_complete_confident_conflict(self):
        for kinds, margin in [([1, 0], 3), ([0, 0], 0.1)]:
            self.net.identify.return_value = (np.array(kinds), margin)
            self.assertIsNone(self.model.predict(self.im))
        self.net.identify.reset_mock()
        for scores in [[3, 0.5, 0], [3, 2, 1.5]]:
            self.inventory.model.locate.return_value = self.points, scores
            self.assertIsNone(self.model.predict(self.im))
        self.net.identify.assert_not_called()

    def test_reject_unrelated_validation_pairs(self):
        train = [self.im] * 12
        kinds = np.tile([0, 1], (12, 1))
        self.net.identify.side_effect = [
            (kinds, np.full(12, 2)),
            (np.zeros_like(kinds), np.ones(12)),
        ]
        with (
            patch(
                "normal_parts.paired_profiles.CountNet.discover", return_value=self.net
            ),
            patch(
                "normal_parts.paired_profiles.contrast_box", return_value=(10, 10, 5, 5)
            ),
        ):
            self.assertIsNone(PairedProfiles.learn(self.inventory, train, train, 42))

    def test_inventory_alarms_take_precedence(self):
        shared = SharedInventory.__new__(SharedInventory)
        shared.pair = Mock()
        shared.mobile = Mock()
        shared.mobile.predict.return_value = (self.im[:, :, 0] > 0, "missing")
        self.assertEqual(shared.predict(self.im)[1], ["missing"])
        shared.pair.predict.assert_not_called()
        shared.mobile.predict.return_value = (self.im[:, :, 0] > 0, "none")
        shared.pair.predict.return_value = self.im[:, :, 0] > 0
        self.assertEqual(shared.predict(self.im)[1], ["paired_appearance"])
