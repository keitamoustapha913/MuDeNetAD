import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_completion import Completion, complete, examples, texture_warning


class CompletionTest(unittest.TestCase):
    def setUp(self):
        self.m = np.zeros((80, 120), bool)
        self.m[15:30, 0:60] = True
        self.h = {
            k: np.zeros_like(self.m)
            for k in ("surplus_review", "wave_range", "indent_repair", "debris_either")
        }
        self.model = Completion(None, 20)

    def test_require_new_warning(self):
        self.assertFalse(texture_warning(self.h))
        for start, end in (
            ("surplus_review", "wave_range"),
            ("indent_repair", "debris_either"),
        ):
            h = dict(self.h)
            h[end] = self.m
            self.assertTrue(texture_warning(h))
            h[start] = self.m
            self.assertFalse(texture_warning(h))

    def test_no_new_alarm_or_round_growth(self):
        self.h["wave_range"] = self.m
        for n in (0, 10):
            m = np.zeros_like(self.m)
            m[:n, :n] = True
            self.assertTrue(all(x is m for x in self.model.options(m, self.h)))

    def test_union_retains_prior_and_includes_both_extensions(self):
        self.h["debris_either"] = self.m
        p = np.zeros_like(self.m, dtype="f")
        p[19, 63] = 0.9
        with patch("normal_parts.site_completion.complete", return_value=p):
            a, b, c = self.model.options(self.m, self.h)
        self.assertTrue(a[19, 61] and not b[19, 61])
        self.assertTrue(b[19, 63] and not a[19, 63])
        np.testing.assert_array_equal(a | b, c)
        self.assertTrue(c[self.m].all())

    def test_restore_shape_at_image_edge(self):
        p = complete(torch.nn.Identity(), self.m, 20)
        self.assertEqual(p.shape, self.m.shape)
        self.assertGreater(p[20, 0], 0.5)
        self.assertEqual(p[20, -1], 0)

    def test_repeatable_noisy_pairs(self):
        p = np.zeros((49, 106), "B")
        p[15:34, :60] = 1
        data = examples([p], 42, 8)
        self.assertTrue(torch.equal(data, examples([p], 42, 8)))
        self.assertTrue((data[:, 1] > data[:, 0]).any())

    def test_unavailable_shapes(self):
        self.assertIsNone(Completion.learn(None, 42))
        span = SimpleNamespace(dense=(None, None, None, 20, [np.zeros_like(self.m)]))
        self.assertIsNone(Completion.learn(span, 42))
