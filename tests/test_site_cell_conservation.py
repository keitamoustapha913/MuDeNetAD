import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts import site_cell_conservation as cells


class ConservationTest(unittest.TestCase):
    def test_motion_reward_rejects_constant_background(self):
        images = np.array([[[0, 511]], [[511, 0]]], dtype="int16")
        hist, joint = cells.statistics(images, np.ones((1, 1, 2), bool))
        self.assertAlmostEqual(joint[511, 0].item(), 0.5)
        p = torch.ones((512, 2))
        p[0, 0] = 0
        scores = cells.objective(p, hist, joint)
        self.assertLess(scores[0], scores[1])
        self.assertEqual(scores[1], 0)

    def test_layout_requires_repeated_components(self):
        labels = np.array([[1, 1, 0, 2, 2], [1, 1, 0, 2, 2]], "i")
        group = SimpleNamespace(regions=lambda im: (None, im, [1, 2]), low=3, count=2)
        layout = cells.layout(group, [labels, labels, labels * 0])
        np.testing.assert_array_equal(layout, np.stack([labels == 1, labels == 2]))
        self.assertIsNone(cells.layout(group, [labels, labels * 0]))

    def test_empty_and_overfilled_regions_get_different_outlines(self):
        regions = np.array([[[1, 1, 1, 0, 0, 0]], [[0, 0, 0, 1, 1, 1]]], bool)
        images = np.array([[[0, 0, 0, 1, 0, 1]], [[0, 1, 0, 0, 1, 0]]])
        bad, good = cells.masks(images, regions, np.array([0.0, 1.0]), [1, 1], (1, 6))
        np.testing.assert_array_equal(bad, [[1, 1, 1, 1, 0, 1]])
        self.assertFalse(good.any())

    def test_seeded_training_and_extreme_colors(self):
        images = cells.codes([np.zeros((4, 5, 3), "B"), np.full((4, 5, 3), 255, "B")])
        self.assertEqual(images.max(), 511)
        stats = cells.statistics(images, np.ones((1, 192, 256), bool))
        a, b = [cells.fit(stats, 42, steps=4) for _ in range(2)]
        np.testing.assert_array_equal(a[0], b[0])
        self.assertTrue(np.isfinite(a[1]))
