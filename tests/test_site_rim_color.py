import unittest

import numpy as np
import torch

from normal_parts.site_rim_color import RimColor, fit, measure, ring


class RimColorTest(unittest.TestCase):
    def setUp(self):
        self.rows = np.array([[1, 30, 30], [-1, 80, 30]])
        self.model = RimColor((8, 12), np.zeros(2), np.ones(2), None, 2.0)
        self.prior = np.zeros((60, 120), bool)
        self.angles = np.ones((2, 128))

    def review(self):
        return self.model.review(self.rows, np.array([3, 5]), self.angles, self.prior)

    def test_partial_change_wraps_across_angle_zero(self):
        self.angles[0, 10:-10] = 0
        mask = self.review()
        self.assertTrue(mask[29, 40] and mask[31, 40])
        self.assertFalse(mask[30, 20] or mask[30, 30] or mask[:, 60:].any())

    def test_protect_local_and_disjoint_warnings(self):
        self.prior[30, 40] = True
        self.assertIs(self.review(), self.prior)
        self.prior[30, 40] = False
        self.prior[:, 80:] = True
        self.assertIs(self.review(), self.prior)

    def test_replace_overlapping_broad_warning_only_above_limit(self):
        self.prior[:] = True
        self.angles[0, :50] = 0
        result = self.review()
        self.assertTrue(result[30, 40] and result[30, 20])
        self.assertFalse(result[30, 90])
        self.model.limit = 3
        self.assertIs(self.review(), self.prior)

    def test_direct_color_score_ignores_neutral_brightness(self):
        im = np.full((60, 120, 3), 120, np.uint8)
        im[:, 60:, 0] += 10
        samples = ring(im, self.rows, self.model.radii)[None]
        scores, _ = measure(samples, self.model.center, self.model.scale, None)
        np.testing.assert_allclose(scores, [[0, 10]])

    def test_learned_scores_follow_rotation_and_preserve_rng(self):
        x = np.full((1, 2, 128, 4, 3), 120, np.float32)
        state = torch.get_rng_state()
        net = fit(x, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        x[:, :, 12:45, :, 0] += 22

        def predict(data):
            return measure(data, self.model.center, self.model.scale, net)

        scores, arcs = predict(x)
        rotated, shifted = predict(np.roll(x, 100, axis=2))
        np.testing.assert_allclose(rotated, scores, atol=1e-5)
        np.testing.assert_allclose(shifted, np.roll(arcs, 100, axis=2), atol=1e-5)
        self.assertGreater(arcs[0, 0, 20], arcs[0, 0, 80])
