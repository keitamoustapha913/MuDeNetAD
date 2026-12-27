import unittest

import numpy as np
import torch
from torch import nn

from normal_parts.block_inspect import Reference, Shared, outlines


class InspectorTest(unittest.TestCase):
    def test_batch_independent(self):
        net = nn.Conv2d(8, 1, 1)
        with torch.no_grad():
            net.weight.fill_(1)
            net.bias.zero_()
        model = Shared(net, net)
        scores = np.array([1.0, 2.0, 3.0, 1.0, 100.0])
        x = torch.zeros(5, 4, 16, 16)
        x[-1, :, 4:8, 4:8] = 1
        shapes = [(40, 60), (50, 70)]
        a, b = outlines(model, x, scores, 3, shapes)
        self.assertFalse(a.any())
        self.assertTrue(b.any())
        self.assertEqual(b.shape, shapes[1])
        single = list(
            outlines(model, x[[0, 1, 2, 4]], scores[[0, 1, 2, 4]], 3, [shapes[1]])
        )
        np.testing.assert_array_equal(single[0], b)

    def test_insufficient_reference(self):
        with self.assertRaises(ValueError):
            Reference.learn([], [])
        with self.assertRaises(ValueError):
            Shared.learn([], 42)
