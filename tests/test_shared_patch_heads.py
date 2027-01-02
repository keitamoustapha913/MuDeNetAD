import unittest

import torch
from torch import nn

from normal_parts.shared_patch_heads import features, maps, simulate, train


class PatchHeadTests(unittest.TestCase):
    def test_paired_edits_share_location_and_leave_input_unchanged(self):
        x = torch.arange(576).float().remainder(251).expand(4, 6, 576).clone()
        original = x.clone()
        edits, y = simulate(x, 9)
        torch.testing.assert_close(x, original)
        torch.testing.assert_close((edits, y), simulate(x, 9))
        for width, z, mask in zip((2, 4, 6), edits.chunk(3), y.chunk(3)):
            copied, altered = z.chunk(2)
            a, b = mask.chunk(2)
            torch.testing.assert_close(a * 2, b)
            self.assertTrue((a.sum(1) == width**2).all())
            outside = (a == 0)[:, None].expand_as(x)
            for view in (copied, altered):
                torch.testing.assert_close(view[outside], x[outside])
                self.assertTrue(((view != x).any(1) == a.bool()).all())

    def test_reference_scaling_ignores_other_queries(self):
        args = [
            torch.ones(35, 12, 576),
            torch.arange(576).expand(35, -1).clone(),
            torch.ones(35, 1, 576),
            torch.ones(35, 576),
            torch.ones(35),
        ]
        x = features(*args)
        for t in args:
            t[-1] = 123
        y = features(*args)
        self.assertEqual(x.shape, (35, 576, 48))
        torch.testing.assert_close(x[:-1], y[:-1])
        self.assertFalse(torch.equal(x[-1], y[-1]))

    def test_branch_order_and_logit_translation(self):
        x = torch.tensor([1.0, 2.0, -3.0]).expand(2, 576, 3)
        p = maps(nn.Identity(), x)
        torch.testing.assert_close(p, maps(nn.Identity(), x + 5))
        self.assertTrue((p[:, 0] > p[:, 1]).all())

    def test_synthetic_class_learning(self):
        y = torch.arange(576).remainder(3)[None]
        x = nn.functional.one_hot(y).float()
        net = train(x, y, 3, 7)
        self.assertTrue((net(x).argmax(-1) == y).all())
        merged = train(x, y, 2, 7)
        self.assertTrue((merged(x).argmax(-1) == y.clamp_max(1)).all())
