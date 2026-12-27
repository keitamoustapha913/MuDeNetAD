import unittest

import numpy as np
import torch

from normal_parts.site_focus import crop, flags, learn, select


class FocusTest(unittest.TestCase):
    def test_select_learns_shifted_location(self):
        y = np.arange(60) % 2
        for offset in (0, 64):
            x = torch.zeros(60, 1, 96, 96)
            x[y == 1, 0, offset : offset + 10, offset : offset + 10] = 2.0
            count, center = select(x, y)
            self.assertEqual(count, 60)
            self.assertGreater(crop(x, center).sum(), 0)
            self.assertTrue(all(abs(c - offset) <= 16 for c in center))

    def test_constant_region(self):
        self.assertIsNone(select(torch.zeros(12, 1, 48, 48), np.arange(12) % 2))

    def test_no_wrapping(self):
        x = torch.zeros(1, 1, 40, 40)
        x[0, 0, -1, -1] = 1
        self.assertEqual(crop(x, (0, 0)).sum(), 0)

    def test_shifted_pattern(self):
        x = torch.zeros(32, 1, 40, 40)
        x[::2, 0, 10:22, 16:18] = 2
        x[1::2, 0, 16:18, 10:22] = 2
        labels = np.arange(32) % 2
        net = learn(x, labels, 7, steps=80)
        moved = torch.roll(x, (4, 6), (-1, -2))
        np.testing.assert_array_equal(net(moved).argmax(1).numpy(), labels)

    def test_flags(self):
        values = [
            [0.2, 0.3, 0],
            [0.4, 0.4, 0],
            [0.3, 0.3, 1],
            [0.6, 0.6, 0],
            [0.8, 0.8, 1],
        ]
        self.assertEqual(flags(values, 2).tolist(), [False, False, True])

    def test_patch_retrieval(self):
        from normal_parts.site_focus import evidence

        x = torch.zeros(32, 1, 40, 40)
        x[::2, 0, 10:22, 16:18] = 2
        x[1::2, 0, 16:18, 10:22] = 2
        labels = np.arange(32) % 2
        net = learn(x, labels, 7, steps=80)
        z = torch.roll(x, (4, 6), (-1, -2))
        e = evidence(net, x, labels, z)
        self.assertTrue((e[:, 0] > 0.99).all())
        self.assertTrue((e[:, 1] > -0.1).all())

    def test_reject_unfamiliar_patch(self):
        v = [
            [0.1, 0.1, 0, 0.7, -1],
            [0.2, 0.2, 0, 0.8, -2],
            [0.99, 0.99, 1, 0.4, -1],
            [0.99, 0.99, 1, 0.9, -1],
        ]
        self.assertEqual(flags(v, 2, True, (3,)).tolist(), [False, True])

    def test_require_both_views_familiar(self):
        v = [
            [0.1, 0.1, 0, 0.7, -1, -5],
            [0.2, 0.2, 0, 0.8, -2, -6],
            [0.99, 0.99, 1, 0.9, -1, -7],
            [0.99, 0.99, 1, 0.9, -1, -5],
        ]
        self.assertEqual(flags(v, 2, False, (3, 5)).tolist(), [False, True])
