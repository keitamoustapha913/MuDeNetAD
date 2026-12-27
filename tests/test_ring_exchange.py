import unittest

import numpy as np
import torch

from normal_parts.ring_exchange import features, fit, proposals


class RingTest(unittest.TestCase):
    def test_constant_surface(self):
        a = features(np.full((128, 128, 3), 64, np.uint8))
        self.assertEqual(a.shape, (32, 32, 24))
        np.testing.assert_allclose(a[:, :, :8], a[:, :, 16:], atol=1e-5)
        self.assertTrue(np.isfinite(a).all())

    def test_external_change(self):
        im = np.full((128, 128, 3), 64, np.uint8)
        f = features(im)[16, 16]
        im[84:88, 64:68] = 200
        g = features(im)[16, 16]
        np.testing.assert_array_equal(f[:16], g[:16])
        self.assertGreater(g[16], f[16])

    def test_strongest_region(self):
        a = np.zeros((10, 10), "f")
        self.assertEqual(proposals(a, a.shape), (0, None))
        a[1, 1] = 3
        a[5:7, 5:7] = 1
        score, mask = proposals(a, a.shape)
        self.assertEqual(score, 4)
        self.assertEqual(mask.sum(), 4)
        self.assertFalse(mask[1, 1])

    def test_repeatable(self):
        x = torch.arange(16 * 32).reshape(32, 16).float() / 512
        state = torch.get_rng_state()
        a = fit(x, 42, steps=4)
        b = fit(x, 42, steps=4)
        torch.testing.assert_close(a(x), b(x), rtol=0, atol=0)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
