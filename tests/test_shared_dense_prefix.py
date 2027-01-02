import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_dense_prefix as pre


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.rows = np.zeros((3, 2, 7))
        self.rows[:, :, 0] = 1
        self.rows[:, :, 2] = -1
        self.rows[:, :, 6] = 14
        self.poses = np.zeros((3, 2, 4))
        self.poses[:, :, 0] = 0.9
        self.poses[:, :, 2] = 50
        self.poses[:, :, 3] = [60, 130]
        self.angles = np.zeros((3, 2))
        self.original = np.tile([50, 76], (3, 1))
        self.lengths = np.tile([100, 152], (3, 1))
        self.old = np.zeros((200, 256), bool)

    def review(self):
        with patch.object(pre, "whole", side_effect=lambda im, p, end, ref: p):
            return pre.compare(
                [self.old],
                self.rows,
                self.angles,
                self.original,
                self.poses,
                self.lengths,
                np.array([100, 152]),
                14,
                2,
                [None] * 3,
                None,
            )

    def test_short_member_uses_companion_length(self):
        self.lengths[-1] = [62, 150]
        short = self.review()["refined"][0]
        self.assertTrue(short[60, 140])
        self.assertFalse(short[60, 180])
        self.lengths[-1] = [62, 100]
        long = self.review()["refined"][0]
        self.assertTrue(long[60, 180])
        self.assertFalse(long[130].any())

    def test_low_quality_does_not_replace_blank_mask(self):
        self.poses[-1, 0, 0] = 0.6
        self.lengths[-1] = [66, 150]
        results = self.review()
        self.assertTrue(results["raw"][0].any())
        self.assertFalse(results["refined"][0].any())

    def test_redirect_requires_both_long_and_direction_change(self):
        self.old[0, 0] = True
        self.lengths[-1] = [66, 150]
        self.angles[-1, 0] = 179
        self.assertIs(self.review()["refined"][0], self.old)
        self.original[-1] = [74, 76]
        result = self.review()["refined"][0]
        self.assertFalse(result[0, 0])
        self.assertTrue(result[60, 140])
        self.angles[-1, 0] = 359
        self.assertIs(self.review()["refined"][0], self.old)

    def test_two_long_parts_require_matching_appearance(self):
        self.original[-1] = [75, 76]
        self.lengths[-1] = [151, 151]
        mask = self.review()["joint"][0]
        self.assertTrue(mask[60, 175] and mask[130, 175])
        self.rows[-1, 0, 2] = 1
        self.assertFalse(self.review()["joint"][0].any())

    def test_two_short_parts_must_exceed_normal_conflicts(self):
        self.original[-1] = [50, 50]
        self.lengths[-1] = [100, 100]
        self.assertTrue(self.review()["refined"][0].any())
        self.original[0] = [50, 50]
        self.lengths[0] = [100, 100]
        self.assertFalse(self.review()["refined"][0].any())

    def test_no_head_no_change(self):
        self.rows[-1, 1, 0] = 0
        self.lengths[-1] = [65, 150]
        self.assertTrue(all(m[0] is self.old for m in self.review().values()))

    def test_network_fits_only_training_pairs(self):
        strips = np.random.default_rng(42).integers(
            256, size=(3, 2, 37, 180), dtype="B"
        )
        state = torch.get_rng_state()

        def infer():
            return pre.occupancy(
                strips, self.original, np.array([100, 152]), 42, n=2, steps=3
            )

        scores = infer()
        self.original[-1] = [76, 50]
        strips[-1] = 0
        np.testing.assert_array_equal(scores[:2], infer()[:2])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_grid_axis_and_transverse_directions(self):
        points = pre.grid(np.array([0, 90]), np.arange(2), np.array([0, 1]))
        np.testing.assert_allclose(points[:, 1, 1], [[1, 1], [-1, 1]], atol=1e-6)

    def test_refine_visible_shaft_from_a_tilted_estimate(self):
        image = np.zeros((200, 256), "B")
        profile = np.zeros(33, "B")
        profile[6:27] = 170
        image[44:77, 50:200] = profile[:, None]
        pose = np.array([0.88, 4.0, 50.0, 60.0])
        refined = pre.whole(image, pose, 140, profile)
        self.assertAlmostEqual(refined[1], 0)
        np.testing.assert_array_equal(refined[2:], pose[2:])

    def test_alignment_chooses_axis_independently_for_each_head(self):
        image = np.zeros((200, 256), "B")
        ref = np.random.default_rng(42).integers(50, 220, (33, 64), dtype="B")
        image[44:77, 50:114] = ref
        image[114:147, 117:181] = np.rot90(ref, 2)
        coarse = pre.grid(
            np.arange(0, 360, 4), np.arange(0, 64, 2), np.arange(-16, 17, 2)
        )
        for point, angle in [([50, 60], 0), ([180, 130], 180)]:
            score, theta, x, y = pre.align(image, point, coarse, ref)
            self.assertGreater(score, 0.99)
            self.assertEqual(theta, angle)
            np.testing.assert_allclose([x, y], point)
