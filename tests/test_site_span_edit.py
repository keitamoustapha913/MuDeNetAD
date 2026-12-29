import unittest

import numpy as np
import torch

from normal_parts import site_span_edit as edit


class SpanEditTest(unittest.TestCase):
    def test_exact_changed_interval(self):
        pairs = torch.tensor([[3.0, 8.0]])
        position = torch.arange(10) + 0.5
        changed, masks = edit.simulate(pairs, position, 60)
        expected = (position < pairs[..., None]) ^ (position < changed[..., None])
        torch.testing.assert_close(masks, expected.float())
        self.assertFalse(masks[2::3].any())
        self.assertTrue((masks[::3].sum((1, 2)) == 5).all())

    def test_partner_effect_and_permutation(self):
        pairs = np.array([[3, 8], [8, 3]] * 10)
        state = torch.get_rng_state()
        for context in (True, False):
            net = edit.fit(pairs, 12, 42, context=context, steps=250)
            a, b, c = edit.scores(net, [[3, 8], [8, 3], [3, 3]])
            np.testing.assert_allclose(a, b[::-1], atol=1e-5)
            if context:
                self.assertGreater(c[0, 3:8].mean(), a[0, 3:8].mean() + 0.2)
            else:
                np.testing.assert_allclose(a[0], c[0], atol=1e-6)
        torch.testing.assert_close(state, torch.get_rng_state())

    def test_separate_intervals_and_clipped_end(self):
        y, x = np.indices((6, 12))
        grid = np.stack([x, y], -1)[None]
        pattern = np.zeros_like(x)
        pattern[1:4] = 1
        mask = np.zeros((1, 12), bool)
        mask[0, 1:3] = True
        mask[0, 9:] = True
        actual = edit.outline(x.shape, grid, mask, pattern, 4)
        expected = np.zeros_like(actual)
        expected[1:4, 1:4] = True
        expected[1:4, 9:] = True
        np.testing.assert_array_equal(actual, expected)
        self.assertFalse(edit.outline(x.shape, grid, mask, pattern * 0, 4).any())
