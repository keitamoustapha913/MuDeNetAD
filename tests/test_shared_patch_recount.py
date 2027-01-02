import unittest

import numpy as np
import torch

from normal_parts.shared_patch_recount import normalize, supported, window


class PatchRecountTests(unittest.TestCase):
    def test_constant_images_have_no_contrast_even_at_borders(self):
        x = torch.ones(3, 1, 21, 21)
        self.assertFalse(normalize(x, 11).any())

    def test_healthy_surplus_is_strict_and_test_scores_do_not_set_limit(self):
        scores = torch.tensor([[5, 4, 1], [6, 3, 2], [4, 2, 0], [9, 8, 7]])
        centers = torch.zeros(4, 3, 2)
        proposals = torch.zeros(2, 3, 2)
        for mask in supported(scores, centers, proposals, 2, 2, 9):
            self.assertEqual(mask.tolist(), [False, True])

    def test_support_uses_last_expected_peak_and_any_nearby_proposal(self):
        scores = torch.tensor([[5, 4, 1], [5, 3, 1], [6, 3, 1]])
        centers = torch.zeros(3, 3, 2)
        centers[1:, 1] = torch.tensor([8, 8])
        proposals = torch.tensor([[[0, 0], [9, 9]], [[0, 0], [10, 10]]])
        alone, agreed = supported(scores, centers, proposals, 1, 2, 11)
        self.assertTrue(alone.all())
        self.assertEqual(agreed.tolist(), [True, False])

    def test_window_clips_and_does_not_change_support(self):
        area = np.ones((8, 10), dtype="B")
        mask = window(area, (0, 9), 3, (16, 20))
        self.assertTrue(area.all())
        self.assertEqual(mask.sum(), 16)
        self.assertTrue(mask[:4, -4:].all())
        self.assertEqual(mask.dtype, np.bool_)
