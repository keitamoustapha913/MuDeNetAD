import unittest

import numpy as np
import torch

from normal_parts import site_sector_completion as sectors


class SectorTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((2, 28, 128), "f")
        self.x[:, 15:20, :] = 100
        self.x[0, :, :10] = 0
        self.p = np.zeros((2, 128), "f")
        self.p[0, :10] = 0.9
        self.p[0, 10] = 0.3
        self.points = np.array([[1, 32, 32], [1, 64, 64]])
        self.limits = (
            None,
            5,
            8,
            0,
            6,
            (12, 23),
            (sectors.cKDTree(np.zeros((1, 28))), 100, (11, 24), 100),
        )

    def predict(self):
        return sectors.predict((96, 96), self.points, self.x, self.p, self.limits, 27)

    def test_longest_wraps_and_caps(self):
        x = np.array([[1, 0, 0, 1, 1], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]], bool)
        np.testing.assert_array_equal(sectors.longest(x), [3, 5, 0])

    def test_soft_boundary_only_widens_supported_gap(self):
        changes = self.predict()
        self.assertTrue(changes["joint_sector"][32, 49])
        self.assertFalse(changes["joint_sector"][32, 32])
        self.assertGreater(changes["soft_sector"].sum(), changes["joint_sector"].sum())

    def test_different_parts_cannot_confirm_each_other(self):
        self.p = self.p[::-1]
        self.assertEqual(set(self.predict()), {"quiet_only", "network_only"})

    def test_background_candidate_is_rejected(self):
        self.points[0, 0] = -1
        self.assertFalse(self.predict())

    def test_rotated_mask(self):
        a = sectors.sector((65, 65), (32, 32), self.p[0] > 0.5, (12, 23), 27)
        b = sectors.sector(
            (65, 65), (32, 32), np.roll(self.p[0], 32) > 0.5, (12, 23), 27
        )
        np.testing.assert_array_equal(np.rot90(a, -1), b)

    def test_constant_offset_invariance(self):
        net = torch.nn.Conv1d(28, 1, 1)
        a = sectors.score(net, self.x[None])
        b = sectors.score(net, self.x[None] + 10)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_product_without_compact_detector_is_unchanged(self):
        out = sectors.extend(None, {42: {"adaptive_band": [1]}}, {}, {})
        self.assertEqual(out[42], {key: [1] for key in sectors.METHODS})

    def test_profile_normalization_removes_gain_and_offset(self):
        np.testing.assert_allclose(
            sectors.normalized(self.x), sectors.normalized(2 * self.x + 8), atol=1e-6
        )

    def test_displacement_wraps_around_seam(self):
        x = self.x[1].copy()
        x[:, 0] = np.roll(x[:, 0], -5)
        moved = sectors.displaced(x)
        self.assertTrue(moved[-1] and moved[0])
        self.assertFalse(moved[64])

    def test_inner_reflection_requires_network_agreement(self):
        self.x[1, 8:12, :16] = 200
        self.p[:] = 0
        self.assertNotIn("deformation", self.predict())
        self.p[1, :16] = 1
        self.assertIn("deformation", self.predict())

    def test_prior_area_selects_closest_extent_only_for_confirmed_gap(self):
        def review(area):
            return sectors.predict(
                (96, 96),
                self.points,
                self.x,
                self.p,
                self.limits,
                27,
                previous_area=area,
            )

        gap = self.predict()["soft_sector"]
        np.testing.assert_array_equal(review(gap.sum())["deformation"], gap)
        whole = review(1400)["deformation"]
        self.assertTrue(whole[32, 15])
        self.assertFalse(gap[32, 15])
        self.p[:] = 0
        self.assertNotIn("deformation", review(1400))
