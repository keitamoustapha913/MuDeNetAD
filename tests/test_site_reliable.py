import unittest

import numpy as np
import torch

from normal_parts.site_reliable import Regional, fit, patches, votes


class ReliabilityTest(unittest.TestCase):
    def test_unreliable_votes_excluded(self):
        p = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]])
        score = votes(p, torch.tensor([1.0, 1.0, 0.85, 0.85]))
        np.testing.assert_array_equal(score, [[1.0, 0.0, 0.0]])
        np.testing.assert_array_equal(votes(p[:, :2], torch.ones(2)), [[0.0, 0.0, 0.0]])

    def test_patch_locality(self):
        im = np.zeros((2, 96, 96, 9), dtype="f")
        im[1, -1, -1] = 200
        x = patches(im)
        self.assertEqual(x.shape[:2], (2, 121))
        self.assertTrue(torch.equal(x[0, :-1], x[1, :-1]))
        self.assertFalse(torch.equal(x[0, -1], x[1, -1]))
        net = Regional(x, 2)
        y = net(x)
        torch.testing.assert_close(y[0, :-1], y[1, :-1])

    def test_contradictory_location(self):
        labels = np.arange(80) % 2
        data = np.zeros((80, 32, 32, 9), dtype="f")
        data[labels == 1, :16, :16] = 200
        net, acc = fit(data, labels, 42, steps=30)
        self.assertGreater(float(acc[0]), 0.95)
        self.assertEqual(float(acc[-1]), 0.5)
        self.assertFalse(net.training)
