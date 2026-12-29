import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_part_inventory as parts


class PartInventoryTest(unittest.TestCase):
    def test_scale_excludes_neighbors_and_rare_extra_peaks(self):
        points = np.tile(
            [[5, 5, 7], [20, 5, 6], [35, 5, 8], [60, 5, 10], [4, 2, 1]], (5, 1, 1)
        )
        points[0, 4, 2] = 5
        cell = np.indices((12, 70))[1] < 50
        self.assertEqual(parts.scale(points, cell), (3, 7))
        self.assertIsNone(parts.scale(points, ~cell))

    def test_voting_finds_disjoint_interiors(self):
        image = np.full((60, 90, 3), 255, "B")
        for x in (20, 65):
            cv.circle(image, (x, 30), 12, (10, 70, 120), -1)
        cell = np.ones(image.shape[:2], bool)
        features, mask = parts.observe(image, cell, 2, 12)
        self.assertTrue(mask[30, 20] and mask[30, 65])
        self.assertFalse(mask[30, 42])
        np.testing.assert_allclose(features[0], features[1])
        self.assertIsNone(parts.observe(image, ~cell, 2, 12))

    def test_learned_counts_ignore_order_and_detect_replacement(self):
        train = np.tile([[[-1.0], [1.0], [1.0]], [[1.0], [-1.0], [1.0]]], (10, 1, 1))
        rows = np.stack([train[0], train[1], np.ones_like(train[0])])
        state = torch.get_rng_state()
        counts = parts.counts(train, rows, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertAlmostEqual(counts[0], counts[1], places=5)
        self.assertGreater(abs(counts[2] - counts[0]), 0.8)
        np.testing.assert_allclose(
            counts, parts.counts(train, rows[::-1].copy(), 42)[::-1]
        )
