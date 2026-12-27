import unittest

import numpy as np
import torch

from normal_parts.site_flex import extend_flex, fit_flex, simulate


class FlexTests(unittest.TestCase):
    def test_two_sides_and_circular_wrap(self):
        z = np.zeros((128, 18), np.float32)
        gap = np.zeros(128, bool)
        gap[0] = True
        z[1] = 255
        side = lambda x: x[:, 0, :1]
        extent = lambda x: (torch.arange(32) < 2).float().repeat(len(x), 1) - 0.5
        nets = (side, extent)
        before = gap.copy()
        np.testing.assert_array_equal(
            np.flatnonzero(extend_flex(nets, z, gap)), [0, 1, 2]
        )
        np.testing.assert_array_equal(
            np.flatnonzero(extend_flex(nets, z, gap, "extent")), [0, 1, 2, 126, 127]
        )
        np.testing.assert_array_equal(gap, before)
        self.assertFalse(extend_flex(nets, z, gap & False).any())

    def test_simulation_has_matched_negative_and_positive_counts(self):
        with torch.random.fork_rng(devices=[]):
            x = torch.zeros(3, 128, 18)
            batch, amp, shift = simulate(x, 32)
            self.assertEqual(batch.shape, (32, 32, 18))
            self.assertTrue((amp[1::2] >= 6).all())
            self.assertFalse(shift[::2].any())
            self.assertTrue((shift.diff(dim=1) <= 0).all())

    def test_reproducible_on_healthy_profiles(self):
        with torch.random.fork_rng(devices=[]):
            z = np.zeros((2, 128, 18), np.float32)
            a, b = [fit_flex(z, 7, steps=2) for _ in range(2)]
            for left, right in zip(a, b, strict=True):
                for x, y in zip(left.parameters(), right.parameters(), strict=True):
                    torch.testing.assert_close(x, y)
