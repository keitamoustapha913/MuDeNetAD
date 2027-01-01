import unittest

import numpy as np
import torch

from spill_gain import fit, gain, review, simulate


class GainTests(unittest.TestCase):
    def test_examples(self):
        for relative, coupled in [(False, False), (True, False), (True, True)]:
            x, y = simulate(7, 128, relative=relative, coupled=coupled)
            self.assertEqual(x.shape, (128, 2 + relative))
            self.assertTrue(torch.isfinite(x).all())
            self.assertTrue(((x[:, 1] >= 0) & (x[:, 1] <= 1)).all())
            self.assertTrue((y.abs() <= 1).all())
            self.assertLess(y.min(), 0)
            self.assertGreater(y.max(), 0)

    def test_scale_and_repetition(self):
        nets = [fit(42, steps=4, relative=True, coupled=True) for _ in range(2)]
        self.assertEqual(gain(nets[0], 10, 15, 0.7, 12), gain(nets[1], 20, 30, 0.7, 24))

    def test_review(self):
        prior = np.array([[True, False, False]])
        mask = np.array([[True, True, False]])
        net = torch.nn.Linear(2, 1)
        torch.nn.init.zeros_(net.weight)
        torch.nn.init.ones_(net.bias)
        np.testing.assert_array_equal(review(net, prior, [mask] * 4), mask)
        np.testing.assert_array_equal(review([net, net], prior, [mask] * 4), mask)
        empty = prior & False
        self.assertIs(review(net, empty, [mask] * 4), empty)
        self.assertIs(review(net, prior, [mask, None, None, None]), prior)
        torch.nn.init.constant_(net.bias, -1)
        self.assertIs(review(net, prior, [mask] * 4), prior)
        with self.assertRaises(ValueError):
            review(net, prior, [mask] * 3)
