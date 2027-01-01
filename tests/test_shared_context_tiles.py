import unittest

import torch

from normal_parts import shared_context_tiles as t


class ContextTests(unittest.TestCase):
    def test_roundtrip_excludes_cross_boundary_contrast(self):
        x = torch.randn(2, 1024, 9)
        z = t.tiles(x)
        torch.testing.assert_close(t.grid(z.reshape(2, 16, 64, 6)[..., 0]), x[:, :, 0])
        x[:, :, 6:] = 100
        torch.testing.assert_close(t.tiles(x), z)

    def test_changing_hidden_region_cannot_change_its_prediction(self):
        bank = torch.randn(24, 16, 384)
        net = t.learn([bank], 42, steps=2)
        q = torch.randn(2, 16, 384)
        q[1] = q[0]
        q[1, 5] += 1
        for name, value in t.predict(q, bank, net):
            torch.testing.assert_close(value[0, 5], value[1, 5])
            if name != "position":
                self.assertFalse(torch.equal(value[0, 3], value[1, 3]))

    def test_constant_bank_and_deterministic_learning(self):
        bank = torch.ones(20, 16, 384)
        state = torch.get_rng_state()
        a, b = [t.learn([bank], 7, steps=2) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(x, y)
        for _, value in t.predict(bank[:1], bank, a):
            torch.testing.assert_close(value, bank[:1])
