import unittest

import torch

from normal_parts import shared_occurrences as occ


class OccurrenceTests(unittest.TestCase):
    def test_scanning_agrees_with_cropped_patches(self):
        im = torch.rand((3, 1, 50, 62), generator=torch.Generator().manual_seed(7))
        net = torch.nn.Conv2d(1, 1, 5)
        scores, pts = occ.scan(im, net, 5)
        patches = occ.crop(im, pts, 5)
        expected = net(patches.flatten(0, 1)[:, None]).reshape(3, 21)
        keep = scores > -1000
        torch.testing.assert_close(scores[keep], expected[keep])

    def test_limit_separates_repeated_items_from_clutter(self):
        scores = torch.tensor(
            [[8.0, 7.0, -1.0, -2.0], [10.0, 6.0, 0.0, -3.0], [9.0, 5.0, 1.0, -1.0]]
        )
        self.assertEqual(occ.count(scores, 2), 3.0)
        self.assertEqual((scores > 3).sum(1).tolist(), [2, 2, 2])

    def test_recover_repeated_motifs_without_count_hint(self):
        x = torch.zeros(24, 1, 64, 80)
        for i in range(len(x)):
            for j in range(3):
                y = 10 + (i * 7 + j * 11) % 40
                u = 10 + j * 24 + i % 6
                x[i, 0, y - 3 : y + 4, u - 3 : u + 4] = 1
                x[i, 0, y - 1 : y + 2, u - 1 : u + 2] = 0
        gap, w, n = occ.discover(x)
        self.assertEqual(n, 3)
        self.assertGreater(gap, 0.1)
        scores, _ = occ.raw(x, w)
        self.assertTrue(((scores > occ.count(scores, n)).sum(1) == 3).all())

    def test_fine_scan_agrees_with_aligned_coarse_peaks(self):
        net = torch.nn.Sequential(
            torch.nn.Conv2d(1, 1, 3, bias=False),
            torch.nn.Identity(),
            torch.nn.Identity(),
        )
        with torch.no_grad():
            net[0].weight.fill_(0)
            net[0].weight[0, 0, 1, 1] = 1
        high = torch.zeros(1, 1, 48, 64)
        high[0, 0, 11:13, 23:25] = 1
        values, points = occ.fine(high, net, 3)
        self.assertAlmostEqual(float(values[0, 0]), 1.0)
        self.assertEqual(points[0, 0].tolist(), [5.5, 11.5])

    def test_unstable_validation_rejects_candidate(self):
        a = torch.tensor([[9.0, 8.0, 1.0]]).repeat(10, 1)
        b = a.clone()
        b[:3, 1] = 1
        self.assertFalse(occ.stable(a, b, 2))
        self.assertTrue(occ.stable(a, a, 2))

    def test_uncertain_counts_do_not_trigger_outlines(self):
        a = torch.tensor([[9.0, 7.0, 2.0], [10.0, 6.0, 3.0]])
        p = torch.tensor(
            [[[20, 20], [60, 60], [15, 80]], [[20, 60], [60, 20], [35, 80]]]
        )

        def mask(scores):
            return occ.outline(a, p, 2, 9, torch.tensor(scores), p[0], (96, 128))

        self.assertFalse(mask([8, 6, 3]).any())
        self.assertTrue(mask([8, 4, 1])[40, 40])
        extra = mask([9, 8, 7])
        self.assertTrue(extra[15, 80])
        self.assertFalse(extra[40, 40])
