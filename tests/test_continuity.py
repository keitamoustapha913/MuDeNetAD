import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.continuity import ContinuityNet, profile


class ContinuityTests(unittest.TestCase):
    def test_interpolation_preserves_absence(self):
        middle = np.zeros((20, 40))
        middle[5:9, :18] = 1
        middle[9:13, 22:] = 1
        p = profile(middle)
        self.assertFalse(p[0, 18:22].any())
        self.assertTrue(np.all(np.diff(p[1, 17:23]) > 0))
        self.assertIsNone(profile(middle * 0))

    def test_synthetic_training_transfers_to_held_out_breaks(self):
        torch.set_num_threads(1)
        z = np.zeros((45, 105), int)
        z[10:20] = 1
        obs = SimpleNamespace(middle=z)
        net = ContinuityNet.fit([obs] * 8, [obs], 10, 42)
        self.assertIsNone(net.detect(z))
        self.assertIsNone(net.detect(z * 0))
        missing = z.copy()
        missing[:, 43:54] = 0
        mask = net.detect(missing)
        self.assertTrue(mask[14, 48])
        self.assertFalse(mask[:, 0].any())
        jump = z.copy()
        jump[:, 48:] = np.roll(jump[:, 48:], 11, axis=0)
        self.assertTrue(net.detect(jump)[18, 48])
