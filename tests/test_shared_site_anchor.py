import unittest

import numpy as np
import torch

from normal_parts.shared_site_anchor import (
    contrast,
    exclude_body,
    fit,
    limits,
    narrow,
    scan,
    window,
)


class AnchorTest(unittest.TestCase):
    def test_contrast_removes_uniform_background(self):
        x = torch.ones(2, 2, 2, 15, 12)
        x[:, 0, :, :4] = 0
        x[:, 0, :, 11:] = 0
        torch.testing.assert_close(contrast(x), torch.tensor([[1.0, 0.0], [1.0, 0.0]]))

    def test_window_moves_with_healthy_body(self):
        x = torch.zeros(2, 3, 32, 32)
        x[:, 0, 10:22, 8:24] = 1
        self.assertEqual(window(x)[1].stop, 16)
        x[:, 0, 10:22, 6:26] = 1
        self.assertEqual(window(x)[1].stop, 12)
        with self.assertRaises(ValueError):
            window(torch.ones_like(x))

    def test_rotating_back_samples_the_opposite_side(self):
        im = np.zeros((32, 32, 3), "B")
        im[16, 6] = 255
        center = np.array([16.0, 16.0])
        result = scan(im, center, center, 32, np.s_[14:19, 4:9], [0, 180])
        self.assertEqual(result[0, 0, 2, 2, 0], 255)
        self.assertFalse(result[1].any())

    def test_learned_scores_reject_other_directions(self):
        x = torch.zeros(8, 6, 2, 15, 12)
        x[::2, 0, :, 7] = 1
        x[1::2, 1, :, 7] = 1
        x[:, 2:, :, :3] = 1
        model = fit(x, 42, steps=60)
        local = fit(narrow(x), 7, steps=60)
        with torch.no_grad():
            scores = model(x.flatten(0, 1)).reshape(8, 6)
            torch.testing.assert_close(scores.argmax(1), torch.arange(8) % 2)
        threshold = limits(model, model, local, x[:, :2], x[:, :2])
        self.assertGreater(threshold["angles"], float(scores[:, 2:].max()))
        self.assertEqual(threshold["signal"], 1.0)

    def test_strong_colors_do_not_supply_tip_evidence(self):
        patches = np.zeros((1, 2, 9, 10, 3), "B")
        patches[0, 0, :, :, 1] = 200
        x = torch.ones(1, 2, 2, 9, 10)
        result = exclude_body(patches, x, 90)
        self.assertEqual(result[:, 0].sum(), 0)
        torch.testing.assert_close(result[:, 1], x[:, 1])
        self.assertEqual(x.min(), 1)
