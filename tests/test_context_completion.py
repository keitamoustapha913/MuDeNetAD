import unittest

import numpy as np
import torch

from context_completion import coverage, learn, prototypes


class CompletionTests(unittest.TestCase):
    def test_out_of_cell_area_has_lower_coverage(self):
        masks = np.zeros((2, 9, 9), np.float32)
        masks[0, 4, :3] = 1
        masks[1, 4, 5:] = 1
        ratios = coverage(masks, [0, 4], (0, 0, 9, 9), masks.sum((1, 2)))
        np.testing.assert_array_equal(ratios, [0, 1])

    def test_visible_and_hidden_parts_partition_normal_outline(self):
        body = np.zeros((57, 57), bool)
        body[26:31, 24:33] = True
        whole = body.copy()
        whole[28, 33:41] = True
        bank, targets, visible = prototypes(body, whole)
        self.assertEqual(len(bank), len(visible))
        self.assertTrue(
            np.allclose(
                (targets[::72] + visible[::72].numpy()).sum((1, 2)), whole.sum()
            )
        )
        self.assertTrue((targets + visible.numpy() <= 1.00001).all())

    def test_repeatable_embedding(self):
        x = torch.rand(100, 31, 31)
        state = torch.get_rng_state()
        net = learn(x, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        torch.testing.assert_close(net(x), learn(x, 7, steps=2)(x))
