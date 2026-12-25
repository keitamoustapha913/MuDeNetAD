import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.compatibility import Compatibility
from normal_parts.mobile_sector import (
    MobileSector,
    corrupt,
    longest_gap,
    probabilities,
    project,
    radial_views,
    train,
)
from normal_parts.paired_extent import PairedExtent
from normal_parts.paired_profiles import PairedProfiles
from normal_parts.sector_check import compare, synthetic
from normal_parts.shared_inventory import SharedInventory


class SectorTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((120, 120, 3), "uint8")
        self.points = np.array([[30, 30, 4], [80, 80, 2]], float)
        self.model = MobileSector(Mock(), 50 / 3, (14, 23), 40, 7, 10)

    def test_longest_gap_wraps_once(self):
        for row, expected in [
            ([1, 1, 0, 1, 0, 1], 3),
            ([1] * 128, 128),
            ([0] * 128, 0),
            ([0, 1, 1, 0, 1], 2),
        ]:
            self.assertEqual(longest_gap(np.array(row, bool)), expected)

    def test_radial_views_follow_pose(self):
        self.image[29:32, 40:57] = 255
        data = radial_views(self.image, self.points, 50 / 3)
        self.assertEqual(data.shape, (2, 128, 18))
        self.assertGreater(data[0, 0].mean(), 200)
        rotated = self.points.copy()
        rotated[:, :2] = np.column_stack([self.points[:, 1], 119 - self.points[:, 0]])
        other = radial_views(np.rot90(self.image), rotated, 50 / 3)
        np.testing.assert_allclose(np.roll(data, -32, axis=1), other, atol=1)

    def test_projection_limits_radius_and_angle(self):
        angles = np.zeros(128, bool)
        angles[[0, 1, 127]] = True
        mask = project(self.image.shape[:2], self.points[0], angles, (14, 23))
        self.assertTrue(mask[30, 50])
        self.assertFalse(mask[30, 40] or mask[30, 54] or mask[30, 10])

    def test_random_erasure_retains_clean_controls(self):
        torch.manual_seed(42)
        data = torch.ones(32, 18, 128)
        x, target = corrupt(data)
        torch.testing.assert_close(x[::4], data[::4])
        self.assertTrue(torch.equal(x != data, target[:, None].expand_as(data).bool()))

    def test_seeded_learning_and_rotation(self):
        z = np.random.default_rng(42).uniform(0, 255, (10, 128, 18)).astype("f")
        a, b = [train(z, 42, steps=2) for _ in range(2)]
        np.testing.assert_allclose(probabilities(a, z), probabilities(b, z))
        np.testing.assert_allclose(
            probabilities(a, np.roll(z, 9, axis=1)),
            np.roll(probabilities(a, z), 9, axis=1),
            atol=1e-6,
        )
        self.assertEqual(synthetic(a, z, 42), synthetic(b, z, 42))

    @patch("normal_parts.mobile_sector.probabilities")
    @patch("normal_parts.mobile_sector.radial_views")
    def test_contrast_must_overlap_gap_on_weakest_center(self, views, prob):
        z = np.zeros((2, 128, 18), "f")
        z[:, :, 0] = 150
        views.return_value = z
        p = np.zeros((2, 128), "f")
        p[1, :16] = 1
        prob.return_value = p
        z[1, 50:85] = 0
        self.assertIsNone(self.model.predict(self.image, self.points))
        z[1, :8] = 0
        self.assertTrue(self.model.predict(self.image, self.points).any())
        self.points[1, 2] = 5
        self.assertIsNone(self.model.predict(self.image, self.points))
        self.assertTrue(
            self.model.predict(self.image, self.points, check_rank=False).any()
        )
        p[1, 10:] = 0
        self.assertIsNone(self.model.predict(self.image, self.points, check_rank=False))

    @patch("normal_parts.mobile_sector.radial_views")
    def test_reject_flat_or_disconnected_band(self, views):
        for indices in [[], [0, 1], [5, 7, 8], [16, 17]]:
            z = np.zeros((2, 128, 18), "f")
            z[:, :, indices] = 200
            views.return_value = z
            self.assertIsNone(
                MobileSector.learn(
                    Mock(locate=Mock(return_value=self.points)),
                    [self.image],
                    [self.image],
                    42,
                )
            )

    def test_sector_replaces_only_low_priority_detail(self):
        shared = SharedInventory.__new__(SharedInventory)
        shared.variant = shared.pair = None
        shared.mobile = Mock()
        shared.mobile.locate.return_value = self.points
        shared.surface = Mock()
        shared.sector = Mock()
        mask = np.zeros(self.image.shape[:2], bool)
        shared.mobile.predict.return_value = mask, "none"
        shared.sector.predict.return_value = ~mask
        shared.surface.predict.return_value = mask, "boundary"
        self.assertEqual(shared.predict(self.image)[1], ["boundary"])
        shared.sector.predict.assert_not_called()
        shared.surface.predict.return_value = mask, "unexplained_detail"
        self.assertEqual(shared.predict(self.image)[1], ["missing_sector"])

    @patch("normal_parts.paired_extent.aligned")
    @patch("normal_parts.paired_extent.lengths")
    def test_normal_pair_veto_and_uncertain_pair_fallback(self, measure, align):
        inv = Mock(radius=20, threshold=1)
        inv.model.locate.return_value = self.points, [3, 2, 0]
        net = Mock(limit=1)
        net.identify.return_value = np.array([0, 0]), 2
        extent = PairedExtent(
            Mock(),
            np.array([54, 81]),
            6,
            (53, 15, 30, 18),
            Compatibility({(0, 1): np.array([1, 0])}, 2),
        )
        pair = PairedProfiles(
            inv,
            net,
            extent.box,
            1,
            0.5,
            Compatibility({(0, 1): np.array([1, 0])}, 2),
            extent,
        )
        align.return_value = np.zeros((2, 49, 106)), None
        measure.return_value = np.array([[79, 51]])
        self.assertIsNone(pair.predict(self.image))
        net.identify.assert_not_called()
        self.assertTrue(compare(pair, self.image))
        self.assertTrue(pair.accept_normal)
        measure.return_value = np.array([[67, 81]])
        self.assertIsNotNone(pair.predict(self.image))
