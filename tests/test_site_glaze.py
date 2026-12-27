import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_glaze as g
from normal_parts.site_glaze_results import apply


class TestGlaze(unittest.TestCase):
    def test_bright_line_requires_smooth_support(self):
        im = np.full((64, 64, 3), 130, "B")
        reg = np.ones(im.shape[:2], bool)
        self.assertFalse(g.ridgemap(im, reg, 100).any())
        im[:, 32] = 220
        self.assertGreater(g.ridgemap(im, reg, 100)[32, 32], 0)
        im[:, 34] = [0, 0, 255]
        self.assertEqual(g.ridgemap(im, reg, 100)[32, 32], 0)

    def test_relative_logits_respect_support(self):
        support = np.eye(24, dtype=bool)

        def net(x):
            return torch.arange(len(x), dtype=torch.float32)

        out = g.predict(net, np.ones(support.shape, "f"), 12, support)
        self.assertEqual(out.sum(), 4)
        self.assertTrue(out[20, 20])
        self.assertFalse(out[~support].any())

    def test_absent_material_abstains(self):
        with patch.object(g, "region", return_value=None):
            self.assertFalse(g.learn([], [], 7)(np.ones((32, 32, 3), "B")).any())

    def test_preserve_existing(self):
        old = {"a": [10, 3, 4], "b": [20, 0, 0]}
        new = apply(old, {"a": [10, 0, 9], "b": [20, 10, 12]})
        self.assertEqual(new, {"a": [10, 3, 4], "b": [20, 10, 12]})
        self.assertEqual(old["b"][2], 0)

    def test_skip_existing_mask(self):
        old = np.eye(4, dtype=bool)
        self.assertIs(g.supplement(None, None, old), old)
        self.assertIs(g.supplement(lambda im: old, None, ~np.ones_like(old)), old)

    def test_no_interior(self):
        im = np.full((32, 32, 3), 100, "B")
        im[:, ::2, 0] = 0
        self.assertIsNone(g.samples([im], np.ones((32, 32), bool), 80, 10, 42))
