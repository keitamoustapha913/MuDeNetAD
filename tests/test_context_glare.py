import unittest

import numpy as np
import torch

from context_glare import BrightReview, brighten, fit, scales
from context_glare_audit import records


class GlareTest(unittest.TestCase):
    def test_constant(self):
        image = np.full((17, 21, 3), [60, 70, 200], dtype=np.uint8)
        x = scales(image)
        torch.testing.assert_close(x, torch.full_like(x, 60 / 255))
        model = BrightReview(None, [x])
        self.assertFalse(model.predict(image, (34, 42)).any())

    def test_repeat(self):
        bank = torch.rand(256, 4)
        shifted = brighten(bank)
        self.assertTrue(((shifted >= bank) & (shifted <= 1)).all())
        state = torch.get_rng_state()
        a, b = [fit(bank, 42, steps=2)(bank) for _ in range(2)]
        torch.testing.assert_close(a, b)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_subset(self):
        row = {"a": [10, 5, 7]}
        runs = {k: [3, 1, 1, [row, row, row]] for k in ("0", "42", "7")}
        data = [["x", {"a": 10}, runs]]
        truth = {"x": {"a": 10}}
        self.assertEqual(len(records(data, truth)), 9)
        runs["7"][-1][-1] = {"a": [10, 6, 7]}
        with self.assertRaises(ValueError):
            records(data, truth)

    def test_guard(self):
        from context_glare_guard import limits, restrict

        local = np.zeros((8, 8), dtype="f")
        local[2, 2] = 0.9
        local[7, 1] = 1.0
        mask = np.zeros_like(local, bool)
        mask[:4, :4] = True
        mask[6:, 6:] = True
        filtered = restrict(mask, local, 0.8)
        self.assertEqual(filtered.sum(), 16)
        self.assertFalse(filtered[7, 1])
        self.assertFalse(filtered[7, 7])
        self.assertEqual(
            limits([torch.full((3, 3, 4), i) for i in (0.25, 0.5, 0.75)]), (0.75, 0.875)
        )

    def test_scales_must_coincide(self):
        from context_glare_guard import excess

        x = torch.tensor([[[0.9, 0.8, 0.7, 0.6], [0.9, 0.8, 0.7, 0.3]]])
        self.assertEqual(
            (excess(x, [0.8, 0.7, 0.6, 0.5]) > 0).tolist(), [[True, False]]
        )

    def test_saturated_channels(self):
        from context_glare_guard import excess, usable

        x = torch.tensor([[[0.1, 0.8, 0.7, 0.6]]])
        levels = usable(([1.0, 0.7, 0.6, 0.5], [1.0, 0.8, 0.7, 0.6]))
        self.assertIsNone(levels[0][0])
        self.assertGreater(float(excess(x, levels[0])[0, 0]), 0.0)
        self.assertFalse(excess(x, [None] * 4).any())
