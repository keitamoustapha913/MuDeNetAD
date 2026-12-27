import unittest

import numpy as np
import torch

from normal_parts.masked_mosaic import (
    blocks,
    fit,
    masks,
    outside,
    patches,
    reference,
    scores,
)


class TestMosaic(unittest.TestCase):
    def test_entire_block_hidden(self):
        idx = torch.arange(1024)
        x = torch.zeros(1, 1024, 8)
        x.reshape(1, 32, 32, 8)[:, 8:16, 16:24] = 1
        context = outside(blocks(x).expand(len(idx), -1, -1), idx)
        visible = (context.abs().sum(1) > 0).reshape(32, 32)
        self.assertEqual(int(visible.sum()), 960)
        self.assertFalse(visible[8:16, 16:24].any())

    def test_independent_patches(self):
        im = np.zeros((128, 128, 3), np.uint8)
        a = patches(im)
        im[8:12, 16:20] = 200
        changed = (patches(im) != a).any(1)
        self.assertEqual(changed.nonzero().flatten().tolist(), [68])

    def test_local_control(self):
        x = torch.rand(4, 1024, 8)
        state = torch.get_rng_state()
        model = fit([x], 42, False, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        ref = reference(x)
        torch.testing.assert_close(
            scores(model, x, ref), scores(model, x, ref, True), atol=0, rtol=0
        )

    def test_strict_calibration(self):
        values = torch.ones(2, 2, 32, 32)
        values[1, 1] *= 2
        a, b = masks(values, torch.ones(2), (120, 80))
        self.assertEqual(a, {})
        self.assertEqual(set(b), {"relation"})
        self.assertEqual(b["relation"].shape, (120, 80))
