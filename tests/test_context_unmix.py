import unittest

import numpy as np
import torch

from context_unmix import learn, mix, proposals


class UnmixTest(unittest.TestCase):
    def test_mask(self):
        x = torch.zeros(2, 2, 32, 32)
        y = torch.full_like(x, 0.2)
        y[:, :, 5:10, 7:12] = 0.9
        z, m = mix(x, y, 0.5, False)
        torch.testing.assert_close(m, (y[:, :1] > 0.5).float())
        torch.testing.assert_close(z, y * m)

    def test_repeat(self):
        bank = torch.rand(12, 2, 32, 32)
        before = torch.get_rng_state()
        a, b = [learn(bank, 0.5, 7, steps=2)(bank) for _ in range(2)]
        torch.testing.assert_close(a, b)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_fallback(self):
        images = np.zeros((1, 32, 32, 3), np.uint8)
        images[0, 10:14, 10:14, 1] = 255
        images[0, 20:24, 20:24, 1] = 255

        def model(x):
            field = torch.full_like(x[:, :1], -2.0)
            field[:, :, 10:14, 10:14] = 1.0
            return field

        a, b, c = proposals(model, images, [(0, (0, 0, 32, 32))], 90)
        self.assertTrue(a[0][11, 11])
        self.assertFalse(a[0][21, 21])
        self.assertTrue(b[0][21, 21])
        np.testing.assert_array_equal(b[0], c[0])

    def test_silhouette_only(self):
        bank = torch.rand(10, 2, 32, 32)
        for mode in ("binary", "oval"):
            net = learn(bank, 0.5, 7, steps=2, stretch=mode)
            self.assertTrue(net.binary)
            self.assertEqual(proposals(net, None, [], 90), [{}, {}, {}])
            z, mask = mix(torch.zeros_like(bank), bank, 0.5, mode)
            torch.testing.assert_close((z[:, :1] > 0.5).float(), mask)

    def test_balance(self):
        from context_unmix import balanced

        self.assertTrue(balanced(300, 100, 1))
        self.assertTrue(balanced(300, 200, 1))
        self.assertFalse(balanced(300, 201, 1))
        self.assertFalse(balanced(300, 99, 1))
        self.assertFalse(balanced(300, 150, 2))
        self.assertFalse(balanced(0, 0, 1))
