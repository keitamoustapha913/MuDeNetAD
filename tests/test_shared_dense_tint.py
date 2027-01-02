import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_dense_tint import agrees, patches, review, segment


class TintTests(unittest.TestCase):
    def setUp(self):
        self.ref = np.zeros(64 * 128**2, "f")
        self.image = np.full((64, 64, 3), 100, "B")
        self.blank = np.zeros((64, 64), bool)
        self.group = (1, 5, np.array([[10, 10]]))

    def test_same_training_masks_with_different_edge_strengths(self):
        sharp, y = patches([self.image], self.ref, 7, count=16)
        faded, z = patches([self.image], self.ref, 7, count=16, fade=True)
        torch.testing.assert_close(y, z)
        self.assertFalse(torch.equal(sharp, faded))

    def test_intersection_over_union_half_keeps_earlier_outline(self):
        small = self.blank.copy()
        small[:10] = True
        big = small.copy()
        big[:20] = True
        self.assertTrue(agrees(small, big))
        big[20] = True
        self.assertFalse(agrees(small, big))

    def test_only_connected_regions_touching_warning_survive(self):
        def net(x):
            z = torch.zeros_like(x)
            z[:, :, 9:12, 9:12] = 1
            z[:, :, 20:22, 20:22] = 1
            return z

        m = segment(self.image, self.group, self.ref, net)
        self.assertEqual(m.sum(), 9)
        self.assertTrue(m[10, 10])

    @patch("normal_parts.shared_dense_tint.segment")
    def test_both_scores_must_exceed_healthy_maxima(self, predict):
        extra = self.blank.copy()
        extra[11, 11] = True
        predict.return_value = extra
        pairs = [(3, 8), (2, 9), (3, 10), (4, 9), (4, 10)]
        output = review(
            [(a, b, self.group) for a, b in pairs],
            2,
            [self.blank] * 3,
            lambda i: self.image,
            self.ref,
            {"faded": None},
        )
        self.assertTrue(output["color"][1].any())
        self.assertFalse(output["joint"][1].any())
        self.assertFalse(output["combined"][0].any())
        self.assertEqual(output["combined"][2].sum(), 2)
        predict.assert_called_once()
