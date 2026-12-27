import unittest

import numpy as np
import torch

from normal_parts.site_arc import confirmed, overlap
from normal_parts.site_bend import features, fit


class ArcTests(unittest.TestCase):
    def test_refine(self):
        self.assertTrue(confirmed(1, 100, [10, 20]))
        self.assertFalse(confirmed(1, 100, [10, 0]))
        self.assertFalse(confirmed(0, 100, [25, 40]))
        self.assertTrue(confirmed(0, 100, [26, 40]))

    def test_overlap(self):
        target = torch.eye(3)[None]
        logits = 20 * target - 10
        self.assertLess(float(overlap(logits, target)), 0.001)
        self.assertGreater(float(overlap(-logits, target)), 0.8)

    def test_fine_resolution(self):
        x = np.ones((2, 48, 48), "f")
        net = fit((x, x), 42, steps=1, fine=True)
        self.assertEqual(net(features(x)).shape, (2, 2, 24, 24))
