import unittest

import numpy as np
import torch

from normal_parts import site_gap_reflection as gap


class GapReflectionTests(unittest.TestCase):
    def test_synthetic_highlights_are_reproducible_and_leave_original_intact(self):
        image = np.full((96, 128, 3), 90, "B")
        a, mask = gap.synthesize(image, np.random.default_rng(42))
        b, truth = gap.synthesize(image, np.random.default_rng(42))
        self.assertTrue(mask.any())
        self.assertTrue((a[mask] > 90).all())
        self.assertTrue((image == 90).all())
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(mask, truth)

    def test_strong_color_and_exterior_excluded(self):
        image = np.full((64, 64, 3), 150, "B")
        image[:32] = (5, 10, 220)
        part = np.zeros((64, 64), bool)
        part[:, 32:] = True
        mask = gap.surface(image, part, 100)
        self.assertTrue(mask[48, 48])
        self.assertFalse(mask[:35].any())
        self.assertFalse(mask[:, :35].any())

    def test_positive_response_requires_exposed_surface(self):
        image = np.full((64, 64, 3), 150, "B")
        net = torch.nn.Linear(6, 1)
        torch.nn.init.ones_(net.bias)
        scores, mask = gap.maps(image, np.zeros((64, 64), bool), 100, 12, net)
        self.assertFalse(scores.any())
        self.assertFalse(mask.any())

    def test_outline_excludes_low_scores_and_requires_strict_improvement(self):
        score = np.array([[4, 2], [3, 1]])
        region = np.array([[True, True], [False, True]])
        self.assertIsNone(gap.outline(score, region, 4))
        np.testing.assert_array_equal(
            gap.outline(score, region, 3), [[True, False], [False, False]]
        )

    def test_no_assortment_keeps_prior(self):
        prior = [(True, False, 0, 0, 0)]
        result = gap.extend(None, {42: {"surplus_vote": prior}}, {})
        for method in gap.METHODS:
            self.assertEqual(result[42][method], prior)
            self.assertIsNot(result[42][method], prior)
