import unittest

import numpy as np
import torch

from normal_parts.shared_witness import Witness, decide, heat, links, sample, votes


class WitnessTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(48, 2, 64, generator=torch.Generator().manual_seed(7))

    def test_constant_surface(self):
        x = sample(np.full((48, 96, 3), 130, np.uint8))
        self.assertEqual(x.shape, (6, 576))
        self.assertTrue((x[:3] == 130).all())
        self.assertFalse(x[3:].any())

    def test_target_and_rim_excluded(self):
        idx, r = links(self.x)
        q = self.x[:1].clone()
        before = votes(q, idx, r)
        q.reshape(1, 2, 8, 8)[:, :, 1:6, 1:6] += 100
        torch.testing.assert_close(before[:, :, 27], votes(q, idx, r)[:, :, 27])

    def test_opposite_motion(self):
        x = self.x.clone()
        x[:, :, 63] = -x[:, :, 0]
        idx, r = links(x, k=2)
        self.assertTrue((idx[:, 0, 0] == 63).all())
        torch.testing.assert_close(votes(x, idx, r)[:, :, 0, 3], x[:, :, 0])

    def test_batch_invariance(self):
        model = Witness(self.x, 42)
        together = model.errors(self.x[:3])
        for name, value in model.errors(self.x[:1]).items():
            torch.testing.assert_close(value, together[name][:1])

    def test_alarm_and_location(self):
        z = torch.ones(5, 2, 64)
        q = z[:2].clone()
        q[1, :, 0] = 12
        mask = decide(heat(z), heat(q))
        self.assertFalse(mask[0].any())
        self.assertTrue(mask[1, 0, 0])
        self.assertFalse(mask[1, -1, -1])
