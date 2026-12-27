import unittest

import numpy as np
import torch

from normal_parts.signed_quantity import Signed, corrected, orient, refine


class TestSigned(unittest.TestCase):
    def test_polarity(self):
        x = np.zeros((10, 20))
        x[0, :] = 2
        self.assertEqual(orient(x), 1)
        self.assertEqual(orient(-x), -1)
        self.assertEqual(orient(7 - x), -1)

    def test_constant(self):
        x = np.ones((5, 1024, 3), "f")
        model = Signed(x, x, 42)
        self.assertEqual(model.maps(x[0], (50, 50)), ({}, {}))

    def test_repeated(self):
        x = np.random.default_rng(42).random((20, 1024, 3), dtype=np.float32)
        state = torch.get_rng_state()
        y = x[:, :, 0]
        a = corrected(refine(x, y, 7, steps=2), x, y)
        b = corrected(refine(x, y, 7, steps=2), x, y)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_mobile(self):
        rng = np.random.default_rng(42)
        x = np.zeros((300, 1024, 1), "f")
        x[np.arange(len(x)), rng.integers(1024, size=len(x)), 0] = 1
        model = Signed(x[:240], x[240:], 42)
        for total, missing in [(0, True), (2, False)]:
            v = np.zeros_like(x[0])
            v[:total] = 1
            maps, sign = model.maps(v, (32, 32))
            self.assertEqual(sign["base"], missing)
            self.assertEqual(sign["net"], missing)
            self.assertGreater(maps["net_signed"].sum(), 0)
            if not missing:
                self.assertEqual(maps["net_signed"].sum(), 2)
