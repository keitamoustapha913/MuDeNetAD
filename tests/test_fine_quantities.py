import unittest

import numpy as np
import torch

from normal_parts.conserved import inputs
from normal_parts.fine_quantities import encode, pool


class FineQuantitiesTest(unittest.TestCase):
    def test_cells(self):
        im = np.full((256, 256, 3), 100, np.uint8)
        self.assertEqual(inputs(im).shape, (1024, 11))
        self.assertEqual(inputs(im, 64).shape, (4096, 11))
        x = torch.zeros(1, 64, 64, 1)
        x[0, :2, 2:4] = 1
        self.assertEqual(pool(x).nonzero().tolist(), [[0, 1, 0]])

    def test_non_linear(self):
        x = torch.zeros(1, 4096, 1)
        x[:, ::2] = 2
        model = (torch.square, torch.zeros(1), torch.ones(1))
        np.testing.assert_array_equal(encode(model, x, False), 1.0)
        np.testing.assert_array_equal(encode(model, x, True), 2.0)

    def test_linear(self):
        x = torch.rand(3, 4096, 1)
        model = (torch.nn.Identity(), torch.zeros(1), torch.ones(1))
        np.testing.assert_array_equal(encode(model, x, False), encode(model, x, True))
